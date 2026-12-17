"""Check the actual OMP wire controls against an isolated loopback recorder."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from test_omp_integration import OmpSandbox, resolve_omp_binary


class Recorder(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, payload))
        # An expected, non-retryable stop. No model or credentials are needed.
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error":{"message":"probe complete","type":"invalid_request_error"}}')


def main():
    with HTTPServer(("127.0.0.1", 0), Recorder) as recorder:
        thread = Thread(target=recorder.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{recorder.server_port}"
        sandbox = OmpSandbox(resolve_omp_binary(None), url, url + "/v1", "qwen4")
        try:
            for provider in ("local-oai-comp", "local-oai-resp", "local-ant-msg"):
                for level in (None, "off", "high", "xhigh"):
                    args = ["--model", f"{provider}/qwen4", "--offline", "--no-title",
                            "--no-session", "--no-tools", "--no-extensions", "--no-skills",
                            "--no-rules", "--no-context-files", "--no-lsp", "--no-pty"]
                    if level:
                        args.extend(["--thinking", level])
                    recorder.requests = []
                    run = sandbox.run_cli([*args, "-p", "Reply OK."], timeout=20)
                    assert len(recorder.requests) == 1, (provider, level, run.stderr[:300])
                    path, body = recorder.requests[0]
                    expected = level or "low"
                    if provider == "local-oai-comp":
                        assert path == "/v1/chat/completions"
                        assert body["enable_thinking"] == (level != "off")
                        if level != "off":
                            assert body["reasoning_effort"] == expected
                            assert body["chat_template_kwargs"]["reasoning_effort"] == expected
                    elif provider == "local-oai-resp":
                        assert path == "/v1/responses"
                        assert body["reasoning"]["effort"] == ("none" if level == "off" else expected)
                    else:
                        assert path == "/v1/messages"
                        if level == "off":
                            assert body["thinking"]["type"] == "disabled"
                        else:
                            assert body["output_config"]["effort"] == expected
                    print(f"{path} {level or 'default'} -> {expected} PASS")
        finally:
            recorder.shutdown()
            thread.join()
            sandbox.cleanup()


if __name__ == "__main__":
    main()
