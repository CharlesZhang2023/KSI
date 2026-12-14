/**
 * Turn-level recovery for OpenAI-compatible gateways that fail over between
 * upstream accounts.
 *
 * Reasoning models return encrypted reasoning items that the Agents SDK
 * replays on every later turn. Only the upstream account that produced them
 * can decrypt them, so when a gateway routes a turn to a different account
 * the request is rejected with a 400 ("encrypted content for item ... could
 * not be verified", "encrypted conversation context could not be
 * validated", "conversation context is not compatible with the available
 * resources"). Without recovery the whole agent run fails and the task or
 * forum agent is retried from scratch, or is lost once retries run out.
 *
 * On exactly those errors this wrapper re-sends the same turn once with the
 * replayed reasoning items removed and item ids dropped (so every item is
 * sent by value). Tool calls, tool outputs and messages are kept, so the
 * conversation is intact; only the model's hidden reasoning from earlier
 * turns is missing on that one turn. Requests that succeed are untouched.
 * A generic gateway rejection has no evidence of invalid state. Retry the
 * unchanged request with bounded backoff, including during state recovery.
 */

type Logger = (message: string) => void;

const GATEWAY_STATE_ERROR_MARKERS = [
  "of type 'function_call' was provided without its required 'reasoning' item",
  "of type 'message' was provided without its required 'reasoning' item",
  'encrypted content for item',
  'encrypted conversation context could not be validated',
  'conversation context is not compatible with the available resources',
];

export function isGatewayStateError(err: unknown): boolean {
  const text = String((err as any)?.message ?? err ?? '').toLowerCase();
  // Some relays return 424-character item ids, then route the next
  // turn to a server accepting only 64. Never shorten a tool call_id.
  if (/^400 invalid 'input\[\d+\]\.id': string too long\. expected a string with maximum length 64\b/.test(text)) {
    return true;
  }
  return GATEWAY_STATE_ERROR_MARKERS.some((marker) => text.includes(marker));
}

/** Drop replayed reasoning items and item ids so the turn is self-contained. */
export function stripGatewayState<T>(input: T): T {
  if (!Array.isArray(input)) return input;
  return input
    .filter((item) => (item as any)?.type !== 'reasoning')
    .map((item) => {
      if (!item || typeof item !== 'object' || !('id' in (item as any))) return item;
      const { id: _id, ...rest } = item as any;
      return rest;
    }) as unknown as T;
}

interface ModelLike {
  getResponse(request: any): Promise<any>;
  getStreamedResponse(request: any): AsyncIterable<any>;
}

export class GatewayFailoverModel implements ModelLike {
  recoveries = 0;

  constructor(
    private readonly inner: ModelLike,
    private readonly log: Logger = () => {},
  ) {}

  async getResponse(request: any): Promise<any> {
    let current = request;
    let stripped = false;
    let statusRetried = false;
    const delays = [2000, 6000, 18000];
    for (;;) {
      try {
        return await this.inner.getResponse(current);
      } catch (err) {
        const message = String((err as any)?.message ?? '').trim();
        // A relay may accept a tool response with 'status', yet reject
        // that optional field when the SDK replays it on the next turn.
        // Preserve the complete tool exchange, including ids and reasoning.
        if (!statusRetried && /^400 Unknown parameter: 'input\[\d+\]\.status'\./i.test(message)
          && Array.isArray(current?.input)) {
          const input = current.input.map((item: any) => {
            if (!item || typeof item !== 'object' || !('status' in item)) return item;
            const { status: _status, ...copy } = item;
            return copy;
          });
          if (input.every((item: any, i: number) => item === current.input[i])) throw err;
          statusRetried = true;
          this.recoveries += 1;
          this.log(`gateway rejected replay status; retrying without item status (recovery #${this.recoveries})`);
          current = { ...current, input };
          continue;
        }
        if (message === '400 The request could not be completed.' && delays.length) {
          const delay = delays.shift()!;
          this.log(`generic gateway 400; retrying unchanged turn in ${delay} ms`);
          await new Promise((resolve) => setTimeout(resolve, delay));
          continue;
        }
        if (stripped || !isGatewayStateError(err) || !Array.isArray(current?.input)) throw err;
        stripped = true;
        this.recoveries += 1;
        this.log(
          `gateway state error; re-sending turn without replayed reasoning (recovery #${this.recoveries})`,
        );
        current = { ...current, input: stripGatewayState(current.input) };
      }
    }
  }

  getStreamedResponse(request: any): AsyncIterable<any> {
    return this.inner.getStreamedResponse(request);
  }
}
