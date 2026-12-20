from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from rag_agentic.models.embedding_transport import new_embedding_http_client
from rag_agentic.models.security import set_ssrf_whitelist_from_raw


def test_embedding_clients_share_keep_alive_transport_and_keep_own_timeouts():
    ports = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            ports.append(self.client_address[1])
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    set_ssrf_whitelist_from_raw("127.0.0.1")
    url = f"http://127.0.0.1:{server.server_port}/embeddings"
    first = new_embedding_http_client(15)
    second = new_embedding_http_client(45)
    try:
        for client in (first, second):
            response = client.request("GET", url)
            assert response.read() == b"ok"
            response.close()

        assert first is not second
        assert first.connection_pool is second.connection_pool
        assert first.config.timeout == 15
        assert second.config.timeout == 45
        assert len(ports) == 2
        assert ports[0] == ports[1]
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
