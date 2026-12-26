"""Check disconnect handling on an isolated loopback server.

For a decode retry, start Qwen4 with the prefix logit cache enabled and
--prefix-cache-disk-mib 0. Run with --port 8087 --words 42000. A full hit
can also come from a normal checkpoint. Look for "prompt tokens after
disconnect" to confirm the low-memory undo path. The prompt must have
completed prefill on this process. If a page that would become writable
has spilled to NVMe, the server resets and a retry can require prefill.

For a prefill disconnect, use a cold prompt and room for 33K tokens:
    python tools/check_disconnect_retry.py --port 8087 --words 16000 --cancel-prefill-ms 900

Adjust the delay for your hardware. Confirm "cancelled during prefill" in
the server log and compare the follow-up to the control. Repeat through
the gateway with a cold prompt. A serial gateway should drop disconnected
clients before restoring sessions or dispatching queued work, and forward
disconnects while waiting for headers or the first token. In-flight GPU
work must drain before a new request can run.
"""
import argparse
import http.client
import json
import time


def request(port, content, limit=16, stream=False):
    body = dict(model="test", messages=[dict(role="user", content=content)],
                max_tokens=limit, temperature=0, seed=42, reasoning_effort="off", stream=stream)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=360)
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status, response.read(256))
        if stream:
            pieces = []
            for line in response:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                choices = json.loads(line[6:])["choices"]
                text = choices[0]["delta"].get("content") if choices else None
                if text:
                    pieces.append(text)
                    if len(pieces) >= 6:
                        print("disconnect", round(time.monotonic()-start, 3), flush=True)
                        return "".join(pieces)
            raise RuntimeError("response finished before disconnect")
        data = json.loads(response.read())
        usage = data["usage"]
        n = usage["prompt_tokens"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        answer = data["choices"][0]["message"]["content"]
        print(json.dumps(dict(seconds=round(time.monotonic()-start, 3), prompt=n, reused=hit,
                              completion_tokens=usage["completion_tokens"])), flush=True)
        return n, hit, answer
    finally:
        conn.close()


def cancel_prefill(port, count, delay_ms):
    """Run against the server or a proxy that propagates client disconnects."""
    control = "Give the numerical result of 17 + 26."
    _, _, expected = request(port, control)
    body = dict(model="test", messages=[dict(role="user", content=" orchard" * count)],
                max_tokens=1, temperature=0, reasoning_effort="off", stream=True)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        time.sleep(delay_ms / 1000)
    finally:
        conn.close()
    start = time.monotonic()
    _, _, answer = request(port, control)
    print("follow_up_seconds", round(time.monotonic() - start, 3), flush=True)
    if not expected or expected != answer:
        raise SystemExit("follow-up differed from the control")
    print("Check the server log for 'cancelled during prefill' to confirm timing.")


def retry(port, count):
    prompt = "Remember code ALPHA.\n" + " apple" * count + "\nStart with ALPHA and count from one to one hundred, one number per line."
    partial = request(port, prompt, 256, True)
    time.sleep(1)
    n, hit, answer = request(port, prompt, 32)
    print("exact_retry", hit == n, "matches_stream", answer.startswith(partial), flush=True)
    return hit == n and answer.startswith(partial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--words", type=int, default=66000)
    parser.add_argument("--cancel-prefill-ms", type=int,
                        help="close during a cold prefill, then compare a short request to its control")
    args = parser.parse_args()
    if args.cancel_prefill_ms is not None:
        if args.cancel_prefill_ms < 1 or args.words < 1:
            parser.error("expected positive delay and word count")
        cancel_prefill(args.port, args.words, args.cancel_prefill_ms)
        raise SystemExit(0)
    request(args.port, "Name one fruit.", 4)
    if not retry(args.port, args.words):
        raise SystemExit("expected full prompt reuse and matching streamed prefix")
