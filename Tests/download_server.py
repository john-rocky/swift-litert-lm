"""Loopback fixture for ModelDownloaderTests."""
import asyncio
from pathlib import Path
import sys

root = Path(sys.argv[1])
chunk = 16 * 1024 * 1024
counts = {}


async def serve(reader, writer):
    try:
        request = (await reader.readuntil(b"\r\n\r\n")).decode()
        first, *lines = request.strip().split("\r\n")
        method, path, _ = first.split()
        headers = dict(line.lower().split(": ", 1) for line in lines if ": " in line)
        span = headers.get("range", "-")
        mode = path.strip("/")
        head = method == "HEAD"
        key = (method, path, span)
        counts[key] = n = counts.get(key, 0) + 1
        with (root / "log").open("a") as log:
            print(method, path, span, file=log)
        large = mode in ("ignore", "range", "change", "missing", "none", "weak", "resume", "redirect", "cdn", "stall")
        size = chunk + 64 if large else 128
        version = "b" if (root / "replace").exists() or mode == "other" else "a"
        tag = f'"{version}"'
        start, end = 0, size - 1
        status = 200
        extra = ""
        if mode == "redirect":
            status = 302
            extra = "Location: /cdn\r\n"
        elif not head and span != "-" and mode != "ignore":
            start, end = map(int, span.removeprefix("bytes=").split("-"))
            status = 206 if headers.get("if-match") == tag else 412
            total = size + (mode == "range")
            first_byte = 0 if mode == "badresume" else start
            extra = f"Content-Range: bytes {first_byte}-{end}/{total}\r\n"
            if start and mode == "change":
                tag = '"b"'
                version = "b"
        if mode == "refused" and not head:
            status = 403
        if mode == "smallchange" and not head:
            tag = '"b"'
        if mode == "weak":
            tag = 'W/"a"'
        if mode in ("digest", "wrong"):
            tag = '"' + ("0" if head or mode == "wrong" else "1") * 64 + '"'
        if mode not in ("none", "restart", "alwayscut") and (mode != "missing" or head):
            extra += f"ETag: {tag}\r\n"
        length = end - start + 1 if status != 302 else 0
        if mode == "short" and not head:
            length -= 1
        if mode != "long" or head:
            extra += f"Content-Length: {length}\r\n"
        writer.write(f"HTTP/1.1 {status} Reply\r\n{extra}Connection: close\r\n\r\n".encode())
        await writer.drain()
        if head or status == 302:
            return
        if mode in ("ignore", "range"):
            await asyncio.wait_for(reader.read(), 10)
            return
        if mode == "resume" and start and n == 1 and not (root / "m.litertlm.dl-bits").exists():
            await asyncio.wait_for(reader.read(), 30)
            return
        if mode in ("cut", "badresume") and not start and n == 1:
            length //= 2
        if mode == "cuts" and n == 1:
            length = min(length, 16)
        if n == 1 and ((mode == "stall" and start == chunk) or (mode == "trickle" and not start)):
            sent = 16 if mode == "stall" else 7
            writer.write(b"a" * sent)
            await writer.drain()
            await asyncio.sleep(4)
            length -= sent
        if mode == "long":
            length += 1
        if mode == "alwayscut" or (mode == "restart" and n == 1):
            length //= 2
        if mode == "park":
            await asyncio.wait_for(reader.read(), 10)
            return
        if mode == "slow":
            await asyncio.sleep(.2)
        while length:
            if mode in ("steady", "restart"):
                await asyncio.sleep(.08)
            count = min(length, 4 if mode in ("steady", "restart") else 65536)
            writer.write(version.encode() * count)
            await writer.drain()
            length -= count
    except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError):
        pass
    finally:
        writer.close()


async def main():
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    print(server.sockets[0].getsockname()[1], flush=True)
    await server.serve_forever()


asyncio.run(main())
