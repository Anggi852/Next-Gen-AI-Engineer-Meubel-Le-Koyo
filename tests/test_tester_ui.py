import json
import re
import subprocess
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.chat import ChatRequest

client = TestClient(app)


def _extract_inline_script(html: str) -> str:
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert scripts, "Inline script not found in static/index.html"
    return scripts[-1]


def _run_tester_ui_js(action_js: str) -> dict:
    response = client.get("/")
    assert response.status_code == 200
    inline_script = _extract_inline_script(response.text)

    harness = f"""
const elements = new Map();
function makeEl(id = "") {{
  return {{
    id,
    value: "",
    disabled: false,
    className: "",
    innerHTML: "",
    innerText: "",
    children: [],
    scrollTop: 0,
    scrollHeight: 100,
    focus() {{}},
    requestSubmit() {{}},
    appendChild(child) {{
      this.children.push(child);
      if (child.id) elements.set(child.id, child);
    }},
    remove() {{
      if (this.id) elements.delete(this.id);
    }},
  }};
}}

for (const id of ["service-status", "chat-window", "user-input", "send-btn", "chat-form", "internal-key-input"]) {{
  elements.set(id, makeEl(id));
}}

const storage = new Map();
global.sessionStorage = {{
  getItem(k) {{ return storage.has(k) ? storage.get(k) : null; }},
  setItem(k, v) {{ storage.set(k, String(v)); }},
  removeItem(k) {{ storage.delete(k); }},
}};

global.document = {{
  getElementById(id) {{
    return elements.get(id) || null;
  }},
  createElement() {{
    return makeEl();
  }},
}};

const fetchCalls = [];
global.fetch = async (url, options = {{}}) => {{
  fetchCalls.push({{ url, options }});
  if (url === "/health") {{
    return {{ ok: true, json: async () => ({{ status: "ok", kb_documents_count: 20 }}) }};
  }}
  return {{
    ok: true,
    json: async () => ({{
      reply: "Balasan uji coba",
      intent: "tanya_produk",
      is_out_of_scope: false,
      sources: [],
      products: [],
      whatsapp_action: {{ recommended: false, phone: null, url: null }},
      cached: false,
      latency_ms: 12,
    }}),
  }};
}};

{inline_script}

(async () => {{
  {action_js}
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(
        ["node", "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed: {proc.stderr}"
    return json.loads(proc.stdout)


def test_tester_ui_sends_valid_chat_request_with_session_id_and_bounded_history():
    result = _run_tester_ui_js(
        """
        for (let i = 1; i <= 7; i++) {
          document.getElementById("user-input").value = `Pertanyaan ke-${i}`;
          await handleChatSubmit({ preventDefault() {} });
        }
        const chatRequests = fetchCalls
          .filter((c) => c.url === "/api/v1/chat")
          .map((c) => JSON.parse(c.options.body));
        console.log(JSON.stringify({ chatRequests }));
        """
    )

    chat_requests = result["chatRequests"]
    assert len(chat_requests) == 7

    session_ids = set()
    for payload in chat_requests:
        validated = ChatRequest.model_validate(payload)
        assert validated.session_id.strip() != ""
        assert len(validated.history) <= 10
        session_ids.add(validated.session_id)

    # All turns in one page session reuse the same session_id
    assert len(session_ids) == 1
    # 7th message should cap history at 10 (not 12)
    assert len(chat_requests[-1]["history"]) == 10


def test_tester_ui_renders_product_recommendations_and_escapes_untrusted_fields():
    result = _run_tester_ui_js(
        """
        appendAssistantMessage({
          reply: "Berikut rekomendasi lemari kayu jati.",
          intent: "tanya_produk",
          is_out_of_scope: false,
          sources: [{ id_faq: "FAQ-01", topik: "<b>Kayu Jati</b>", score: 0.9 }],
          products: [
            {
              product_id: 42,
              name: "Lemari Jati <script>alert(1)</script>",
              category: "Lemari",
              price: 12500000,
              image: "https://example.com/lemari.jpg",
              images: ["https://example.com/lemari.jpg"],
              description: "Kayu jati solid Jepara",
              material: "Kayu Jati Solid",
              production_time: "30 hari",
              stock_status: "Tersedia",
              featured: true,
              created_at: "2026-01-01T00:00:00Z",
            },
            {
              product_id: 43,
              name: "Meja Makan Jati",
              category: "Meja",
              price: 4500000,
              image: "javascript:alert(1)",
              images: [],
              description: "Finishing natural",
              material: "Kayu Jati",
              production_time: "7 hari",
              stock_status: "Tersedia",
              featured: false,
              created_at: "2026-01-01T00:00:00Z",
            }
          ],
          whatsapp_action: { recommended: false, phone: null, url: null },
          cached: false,
          latency_ms: 45,
        });
        const chatWindow = document.getElementById("chat-window");
        console.log(JSON.stringify({ html: chatWindow.children[0].innerHTML }));
        """
    )

    rendered = result["html"]
    assert "Lemari Jati &lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert "Meja Makan Jati" in rendered
    assert "12.500.000" in rendered
    assert "4.500.000" in rendered
    assert "Kayu Jati Solid" in rendered
    assert "Tersedia" in rendered
    assert "https://example.com/lemari.jpg" in rendered
    assert "javascript:alert(1)" not in rendered
    assert "&lt;b&gt;Kayu Jati&lt;/b&gt;" in rendered


def test_tester_ui_sends_optional_internal_key_header_without_leaking_server_secret():
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="internal-key-input"' in response.text
    assert 'type="password"' in response.text

    result = _run_tester_ui_js(
        """
        document.getElementById("internal-key-input").value = "";
        document.getElementById("user-input").value = "Halo";
        await handleChatSubmit({ preventDefault() {} });

        document.getElementById("internal-key-input").value = "  my-local-secret  ";
        document.getElementById("user-input").value = "Bahan kayu apa?";
        await handleChatSubmit({ preventDefault() {} });

        const headersList = fetchCalls
          .filter((c) => c.url === "/api/v1/chat")
          .map((c) => c.options.headers);
        console.log(JSON.stringify({ headersList }));
        """
    )

    headers_without_key, headers_with_key = result["headersList"]
    assert "x-internal-key" not in headers_without_key
    assert headers_with_key["x-internal-key"] == "my-local-secret"
