"""Synthetic, loopback-only Extensa server probe. Run on an isolated test server."""
import argparse
import base64
import http.client
import json
import struct
import time
import zlib


def request(port, content, limit=16):
    body = dict(model="test", messages=[dict(role="user", content=content)],
                max_tokens=limit, temperature=0, seed=42, reasoning_effort="off", stream=False)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=360)
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status, response.read(256))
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


def image(w, h, color):
    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = (b"\0" + bytes(color)*w)*h
    png = b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header) + block(b"IDAT", zlib.compress(rows, 1)) + block(b"IEND", b"")
    return dict(type="image_url", image_url=dict(url="data:image/png;base64,"+base64.b64encode(png).decode()))


def vision(port):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    images = [image(1280, 640, color) for color in colors]
    for label in ("cold", "same RGB", "changed RGB"):
        if label == "changed RGB":
            images[0] = image(1280, 640, (255, 255, 0))
        content = [dict(type="text", text=label)] + images + [
            dict(type="text", text="Name the three colors in order in English. Only list colors.")]
        _, _, answer = request(port, content, 24)
        expected = ["yellow" if label == "changed RGB" else "red", "green", "blue"]
        positions = [answer.lower().find(color) for color in expected]
        if min(positions) < 0 or positions != sorted(positions):
            raise RuntimeError("incorrect image result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    request(args.port, "Name one fruit.", 4)
    vision(args.port)
