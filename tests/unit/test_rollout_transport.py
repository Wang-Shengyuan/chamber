"""Race a peer's idle close against the first bytes of a reused POST."""

import asyncio
from contextlib import asynccontextmanager, suppress

import aiohttp
import httpx
import pytest

from chamber.rollout import transport
from chamber.rollout.transport import JsonHttp, proxy_post, proxy_session


@asynccontextmanager
async def peer(outcomes, idle_close=None):
    calls = []
    connections = []
    finished = asyncio.Event()

    async def handle(reader, writer):
        connections.append(writer)
        number = len(connections)
        try:
            while True:
                headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
                length = int(headers.split("content-length: ")[1].split("\r")[0])
                await reader.readexactly(length)
                calls.append(number)
                result = outcomes[len(calls) - 1]
                if result == "drop":
                    # Synchronize the idle timer with the next write, before
                    # returning any response bytes. No sleep-based race.
                    return
                if result == "hang":
                    await finished.wait()
                    return
                status = 200 if result == "partial" else result
                writer.write(f"HTTP/1.1 {status} Test\r\nContent-Length: 2\r\n\r\n".encode())
                if result == "partial":
                    return
                writer.write(b"{}")
                await writer.drain()
                if idle_close and number == 1:
                    await idle_close.wait()
                    return
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
        try:
            yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", calls
        finally:
            finished.set()
            for writer in connections:
                writer.close()


@pytest.mark.parametrize("library", ["httpx", "aiohttp"])
@pytest.mark.parametrize("result", ["drop", "twice", "fresh", "hang", "partial", 400, 500])
def test_pooled_post(library, result):
    async def main():
        timeout = 0.25 if result == "hang" else 3
        outcomes = {
            "fresh": ["drop", 200],
            "twice": [200, "drop", "drop", 200],
            "drop": [200, "drop", 200],
        }.get(result, [200, result, 200])
        async with (
            peer(outcomes) as (url, calls),
            proxy_session(timeout=aiohttp.ClientTimeout(total=timeout)) as session,
            JsonHttp(timeout_s=timeout) as client,
        ):

            async def post():
                if library == "httpx":
                    return (await client.exchange(url, {}))[0]
                async with proxy_post(session, url, json={}) as response:
                    await response.read()
                    return response.status

            if result != "fresh":
                assert await post() == 200
            if result == "hang":
                with pytest.raises(TimeoutError):
                    await post()
            elif result in ("fresh", "twice", "partial"):
                with pytest.raises((httpx.RemoteProtocolError, aiohttp.ClientError)):
                    await post()
            else:
                assert await post() == (200 if result == "drop" else result)
            expected = [1] if result == "fresh" else [1, 1]
            if result in ("drop", "twice"):
                expected.append(2)
            assert calls == expected

    asyncio.run(main())


@pytest.mark.parametrize("library", ["httpx", "aiohttp"])
@pytest.mark.parametrize("expired", [False, True])
def test_idle_socket_retirement(library, expired, monkeypatch):
    assert transport.KEEPALIVE_S == 2
    if expired:
        monkeypatch.setattr(transport, "KEEPALIVE_S", 0.01)

    async def run():
        close = asyncio.Event()
        async with (
            peer([200, 200], None if expired else close) as (url, calls),
            proxy_session() as session,
            JsonHttp() as client,
        ):

            async def post():
                if library == "httpx":
                    return await client.post(url, {})
                async with proxy_post(session, url, json={}) as response:
                    return await response.json(content_type=None)

            assert await post() == {}
            if expired:
                await asyncio.sleep(0.03)
            else:
                # Release the idle server socket as the next POST starts.
                close.set()
            assert await post() == {}
            assert calls == [1, 2]

    asyncio.run(asyncio.wait_for(run(), 3))
