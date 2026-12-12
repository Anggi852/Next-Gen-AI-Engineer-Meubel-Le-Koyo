
import re
from typing import Any, Dict, Sequence, Tuple


class GuardrailService:
    """
    Guardrail and Intent Classification service.
    Detects out-of-scope questions and categorizes user requests into:
    - tanya_produk
    - sistem_tabung
    - custom_order
    - out_of_scope
    """

    OUT_OF_SCOPE_PATTERNS = [
        r'\b(politik|presiden|pemilu|menteri|dpr|partai)\b',
        r'\b(sepak\s*bola|skor|pertandingan|liga|mu|liverpool|chelsea)\b',
        r'\b(resep|masak|bumbu|kue|goreng|nasi\s*goreng)\b',
        r'\b(cuaca|hujan|suhu|ramalan)\b',
        r'\b(hp|handphone|android|iphone|layar\s*sentuh|laptop|komputer|coding|python|javascript|java)\b',
        r'\b(pidato|puisi|skripsi|tugas\s*sekolah|pr|matematika|fisika|kuantum|biologi)\b',
        r'\b(catur|game|mobile\s*legends|ff|free\s*fire|pubg)\b',
        r'\b(saham|crypto|bitcoin|investasi\s*bodong|pinjol)\b',
        r'\b(obat|sakit|dokter|penyakit|resep\s*obat)\b',
        r'\b(wisata|tempat\s*wisata|rekreasi|liburan|hotel|penginapan|destinasi|objek\s*wisata)\b',
    ]

    TABUNG_PATTERNS = [
        r'\b(tabung|menabung|sistem\s*tabung|nyicil|nyicel|cicilan|cicil|dp|uang\s*muka|duit\s*muka|duit\s*mka|setor|setoran|angsuran)\b',
        r'\b(belum\s*lunas|dialihkan|uang\s*hangus|bunga|denda)\b'
    ]

    CUSTOM_PATTERNS = [
        r'\b(nempa|custom|pesan\s*khusus|pesanan\s*khusus|buatkan|bikin\s*sendiri)\b',
        r'\b(plafon|mentok\s*atap|kitchen\s*set|meja\s*sultan|gebyok|gazebo|pendopo|daun\s*meja|kayu\s*utuh)\b',
        r'\b(ukuran\s*sendiri|desain\s*sendiri|sesuai\s*keinginan)\b',
        r'\b(ukuran|dimensi)\b.*\b(bisa|biso|dapat|boleh|bs|bsa)\b.*\b(ubah|diubah|ganti|diganti|sesuaikan)\b'
    ]

    PRODUCT_PATTERNS = [
        r'\b(produk|katalog|kayu\s*jati|mahoni|lemari|kursi|meja|dipan|tempat\s*tidur|tolet|rias)\b',
        r'\b(kamar\s*set|pintu\s*3|pintu\s*4|bongkar\s*pasang|knock\s*down)\b',
        r'\b(stok|ready|harga|ongkir|ongkos\s*kirim|antar|pengiriman|jambi|jepara|garansi|finishing)\b',
    ]

    CONTACT_PATTERNS = [
        r'\b(nomor|no\.?\s|wa\b|whatsapp|telepon|telp|contact|kontak|alamat|lokasi|dimana|di\s*mana|alamat\s*kedai|alamat\s*toko)\b',
        r'\b(pak\s*(lik|nanang|suryadi)|pemilik|owner|pengusaha)\b',
        r'\b(hubungi|menghubungi|tanya\s+ke|bertanya\s+ke)\s+(siapa|kemana|ke\s+mana)\b',
        r'\b(jam\s*(buka|tutup|operasional)|buka\s*jam|closing\s*time)\b'
    ]

    GREETING_PATTERNS = [
        r'^(?:h+a+l+o+|h+a+i+|h+e+l+o+|h+i+|h+e+y+|p+|t+e+s+t?)(?:[\s,]+(?:kak|kakak|min|admin|mas|mbak|pak|bu|bang|bg|bro|sis))?[!.?,\s]*$',
        r'^(?:ass?alam+u?\'?\s*alaikum(?:\s+wr\.?\s*wb\.?)?|salam)(?:[\s,]+(?:kak|kakak|min|admin|mas|mbak|pak|bu|bang|bg))?[!.?,\s]*$',
        r'^(?:permisi+|punten)(?:[\s,]+(?:kak|kakak|min|admin|mas|mbak|pak|bu|bang|bg))?[!.?,\s]*$',
        r'^(?:(?:selamat\s+)?(?:pagi+|siang+|sore+|malam+))(?:[\s,]+(?:kak|kakak|min|admin|mas|mbak|pak|bu|bang|bg))?[!.?,\s]*$',
        r'^(?:apa\s+kabar|gimana\s+kabar)(?:nya)?(?:[\s,]+(?:kak|kakak|min|admin|mas|mbak|pak|bu|bang|bg))?[!.?,\s]*$',
    ]

    ACKNOWLEDGMENT_PATTERNS = [
        r'^(?:(?:terima\s*kasih|makasih+|trims|thanks|thank\s*you)(?:[\s,]+(?:banyak|ya+|yaa+|banget|kak|mas|mbak|min|admin))*)[!.?,\s]*$',
        r'^(?:(?:o+k+e+|o+k+|siap+|baik+|sip+|paham+|mengerti+|mantap+|noted)(?:[\s,]+(?:siap+|baik+|sip+|paham+|terima\s*kasih|makasih+|ya+|yaa+|kak|mas|mbak|min|admin))*)[!.?,\s]*$',
    ]

    def is_hard_out_of_scope(self, text: str) -> bool:
        lower_text = text.lower().strip()
        return any(
            re.search(pattern, lower_text)
            for pattern in self.OUT_OF_SCOPE_PATTERNS
        )

    def is_greeting(self, text: str) -> bool:
        lower_text = text.lower().strip()
        return any(
            re.search(pattern, lower_text)
            for pattern in self.GREETING_PATTERNS
        )

    def is_acknowledgment(self, text: str) -> bool:
        lower_text = text.lower().strip()
        return any(
            re.search(pattern, lower_text)
            for pattern in self.ACKNOWLEDGMENT_PATTERNS
        )

    def infer_history_intent(self, history: Sequence[Dict[str, Any]]) -> str:
        for msg in reversed(history):
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
            if role != "user" or not content:
                continue
            intent, is_oos = self.classify_intent(content)
            if not is_oos:
                return intent
        return "tanya_produk"

    def is_contact_question(self, text: str) -> bool:
        lower_text = text.lower().strip()
        return any(
            re.search(pattern, lower_text)
            for pattern in self.CONTACT_PATTERNS
        )

    def is_tabung_question(self, text: str) -> bool:
        lower_text = text.lower().strip()

        tabung_variants = [
            r'\b(tabung|menabung|sistem\s*tabung|nyicil|nyicel|cicilan|cicil|dp|uang\s*muka|duit\s*muka|duit\s*mka|setor|setoran|angsuran)\b',
            r'\b(bisa|biso)\s+(nyicil|nyicel|cicil|angsuran)\b'
        ]

        return any(
            re.search(pattern, lower_text)
            for pattern in tabung_variants
        )

    def classify_intent(self, text: str) -> Tuple[str, bool]:
        lower_text = text.lower().strip()

        # 1. Owner contact questions stay in scope.
        if self.is_contact_question(lower_text):
            return "tanya_produk", False

        # 2. Hard out-of-scope protection.
        if self.is_hard_out_of_scope(lower_text):
            return "out_of_scope", True

        # 3. Sistem Tabung.
        if self.is_tabung_question(lower_text):
            return "sistem_tabung", False

        # 4. Custom / Nempa.
        for pattern in self.CUSTOM_PATTERNS:
            if re.search(pattern, lower_text):
                return "custom_order", False

                # 5. Product-related questions.
        for pattern in self.PRODUCT_PATTERNS:
            if re.search(pattern, lower_text):
                return "tanya_produk", False

        # 6. Furniture-related questions.
        furniture_context = [
            "beli", "pesan", "toko", "kayu", "perabot",
            "meubel", "furnitur", "mebel", "koyo", "nanang"
        ]

        if any(word in lower_text for word in furniture_context):
            return "tanya_produk", False

        return "out_of_scope", True

# Singleton instance
guardrail_service = GuardrailService()
