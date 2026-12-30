import os, asyncio, sys, json, time, hashlib
from pathlib import Path
from vllm_omni.clients.duplex import DuplexClient, read_pcm16_wav
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

path = Path("tests/assets/minicpmo_4_5/response_required_16k.wav")
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "2e5fd4eb3ee434ce107ee3a0591fa624a33f7683c7462f45fe651c443c9af941"
)
pcm = read_pcm16_wav(path)
out = Path(sys.argv[1])


async def one(barrier):
    cfg = create_duplex_session_config(
        modalities=("text",),
        temperature=0.0,
        extra_body={"force_listen_count": 5, "ls_speak_threshold": 0.0},
    )
    async with DuplexClient(
        "ws://127.0.0.1:18096/v1/realtime",
        model=os.environ["MODEL_PATH"],
        config=cfg,
        reconnect=None,
        handshake_timeout_s=100,
    ) as client:
        await barrier.wait()
        await client.stream_pcm(pcm, chunk_ms=1000)
        await barrier.wait()
        await client.commit(create_response=False)
        async for res in client.responses():
            if res.decision == "listen":
                continue
            await res.wait()
            assert res.done_event.raw["response"]["status"] == "completed"
            assert res.text.strip()
            return res.text
        raise RuntimeError("session ended without a reply")


async def main():
    orders = [[1, 2, 8, 4], [2, 4, 1, 8], [4, 8, 2, 1], [8, 1, 4, 2]]
    for i, b in [(i, b) for i, order in enumerate(orders, 1) for b in order]:
        label = f"r{i}-b{b}"
        (out / "target").write_text(label)
        print(label, flush=True)
        print("target", b, flush=True)
        barrier = asyncio.Barrier(b)
        start = time.time()
        ans = await asyncio.wait_for(
            asyncio.gather(*(one(barrier) for i in range(b))), timeout=210
        )
        print("completed", b, ans, flush=True)
        with (out / "clients.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        group=label,
                        target=b,
                        responses=ans,
                        start=start,
                        finish=time.time(),
                    ),
                    ensure_ascii=False,
                ),
                file=f,
            )
        await asyncio.sleep(2)


asyncio.run(main())
