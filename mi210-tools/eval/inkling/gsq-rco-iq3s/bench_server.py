import pathlib, subprocess, sys, json, time, urllib.request, signal, socket, hashlib, os
if len(sys.argv) != 4:
    raise SystemExit('Usage: INKLING_MODEL=... DSPARK_MODEL=... python bench_server.py plain|dspark TAG BIN_DIR')
ROOT = pathlib.Path(os.environ.get('BENCH_ROOT', 'bench-results')).resolve()
mode, tag = sys.argv[1:3]
B = pathlib.Path(sys.argv[3]).resolve()
M = os.environ['INKLING_MODEL']
D = os.environ.get('DSPARK_MODEL', '')
if mode not in ('plain', 'dspark') or pathlib.Path(tag).name != tag:
    raise SystemExit('Use mode plain or dspark and a simple output tag')
if mode == 'dspark' and (not D):
    raise SystemExit('DSPARK_MODEL is required for dspark mode')
outdir = ROOT / 'server-results' / tag
outdir.mkdir(parents=True, exist_ok=False)
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
args = [str(B / 'llama-server'), '-m', M, '-ngl', '99', '-fa', 'on', '-c', '16384', '-np', '1', '-t', '8', '-b', '2048', '-ub', '512', '-ctk', 'f16', '-ctv', 'f16', '--jinja', '--reasoning-effort', 'high', '--host', '127.0.0.1', '--port', str(port), '--no-webui']
if mode == 'dspark':
    args += ['-md', D, '-ngld', '99', '--spec-type', 'draft-dspark', '--spec-draft-n-max', os.getenv('BENCH_K', '3')]
args += json.loads(os.getenv('BENCH_SERVER_ARGS', '[]'))
(outdir / 'command.json').write_text(json.dumps(args, indent=2))
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def call(route, payload=None, timeout=150):
    data = None if payload is None else json.dumps(payload).encode()
    with op.open(urllib.request.Request(f'http://127.0.0.1:{port}' + route, data=data, headers={'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)
prompts = ['Write a Python function that parses an ISO-8601 duration string like P3DT4H5M into total seconds, with unit tests.', 'Explain how a B+ tree handles insertion when a leaf node overflows. Be concrete and step by step.', 'A train leaves at 9:40 and travels 315 km at 84 km/h, then stops 12 minutes, then travels 140 km at 70 km/h. When does it arrive? Show your work.', 'Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle.', '\u7528\u4e2d\u6587\u89e3\u91ca\u4e00\u4e0b\u4e3a\u4ec0\u4e48 GPU \u4e0a\u7684\u77e9\u9635\u4e58\u6cd5\u8981\u505a\u5206\u5757\uff08tiling\uff09\uff0c\u5e76\u4e3e\u4e00\u4e2a\u5177\u4f53\u7684\u4f8b\u5b50\u3002', 'Write a bash script that finds the 10 largest files under a directory, skipping .git folders, and prints sizes in human-readable form.']
results = []
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
with (outdir / 'server.log').open('w') as log:
    srv = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if srv.poll() is not None:
                raise RuntimeError('Server exited before ready')
            try:
                if call('/health', timeout=2).get('status') == 'ok':
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('Server readiness timeout')

        def chat(prompt, n=256, effort='high'):
            p = {'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': n, 'temperature': float(os.getenv('BENCH_TEMP', '0')), 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0, 'seed': 1, 'stream': False, 'cache_prompt': False, 'reasoning_effort': effort}
            start = time.monotonic()
            r = call('/v1/chat/completions', p)
            t = r.get('timings', {})
            u = r.get('usage', {})
            n = u.get('completion_tokens', t.get('predicted_n'))
            result = {'prompt': prompt, 'response': r, 'wall_seconds': time.monotonic() - start, 'completion_tokens': n, 'decode_seconds': t.get('predicted_ms', 0) / 1000}
            result['tps'] = n / result['decode_seconds'] if result['decode_seconds'] else None
            return result
        warm = chat('Compute 17 + 25. Answer in one short sentence.', 128, 'minimal')
        (outdir / 'smoke.json').write_text(json.dumps(warm, ensure_ascii=False, indent=2))
        print('SMOKE ' + json.dumps(warm['response'], ensure_ascii=False), flush=True)
        for i, prompt in enumerate(prompts[:int(os.getenv('BENCH_PROMPTS', '6'))]):
            result = chat(prompt, int(os.getenv('BENCH_TOKENS', '256')))
            results.append(result)
            (outdir / 'responses.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(json.dumps({'mode': mode, 'prompt': i, 'tokens': result['completion_tokens'], 'tps': result['tps'], 'timings': result['response'].get('timings')}), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=10)
n = sum((r['completion_tokens'] for r in results))
sec = sum((r['decode_seconds'] for r in results))
dn = sum((r['response'].get('timings', {}).get('draft_n', 0) for r in results))
da = sum((r['response'].get('timings', {}).get('draft_n_accepted', 0) for r in results))
summary = {'mode': mode, 'tag': tag, 'prompts': len(results), 'temperature': float(os.getenv('BENCH_TEMP', '0')), 'reasoning_effort': 'high', 'generation_limit': int(os.getenv('BENCH_TOKENS', '256')), 'completion_tokens': n, 'decode_seconds': sec, 'tps_token_weighted': n / sec, 'draft_tokens': dn, 'accepted_draft_tokens': da, 'acceptance': da / dn if dn else None}
summary['native_decode_tps'] = sum((r['response']['timings']['predicted_per_second'] * r['decode_seconds'] for r in results)) / sec
(outdir / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary), flush=True)
