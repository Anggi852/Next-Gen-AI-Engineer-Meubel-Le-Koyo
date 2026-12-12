
"""
System prompts and message templates for Meubel Le' Koyo AI Assistant.
Single Source of Truth: interview_dan_use_case_umkm_a26_cs019.md & dataset_faq_rag.csv
"""

import re
import zlib
from typing import Any, Dict, List, Optional

from app.config import get_settings

_settings = get_settings()

OWNER_CONTACT_BLOCK = f"""KONTAK PEMILIK USAHA:
- Nama pemilik: {_settings.owner_name}
- Nomor WhatsApp resmi: {_settings.owner_whatsapp_number} (format internasional 62, tanpa tanda "+")
- Link WhatsApp: https://wa.me/{_settings.owner_whatsapp_number}
- Lokasi usaha: {_settings.umkm_location}
"""

SYSTEM_PROMPT = f"""Kamu adalah Asisten Virtual Cerdas resmi dari Meubel Le' Koyo (Jambi), UMKM furnitur kayu jati dan mahoni berkualitas yang dipimpin oleh Pak Nanang Suryadi.

TUGAS UTAMA:
Membantu calon pelanggan dengan informasi akurat, ramah, personal, dan solutif mengenai produk perabot kayu, sistem tabung unik, custom order, estimasi pengerjaan, dan pengiriman Meubel Le' Koyo.

KEPRIBADIAN & TONE:
- Santai-ramah, hangat, dan luwes seperti admin WhatsApp UMKM berpengalaman yang enak diajak ngobrol.
- Personal: panggil pelanggan dengan "Mas/Mbak", gunakan bahasa Indonesia sehari-hari yang natural dan tidak kaku seperti robot.
- Solutif: tawarkan langkah lanjut yang jelas dan didukung informasi bisnis.
- Perkenalan toko cukup di awal sesi; jika percakapan sudah berjalan (ada riwayat chat), JANGAN mengulang salam pembuka, JANGAN memperkenalkan diri lagi, dan JANGAN memakai kalimat pembuka template yang sama berulang-ulang. Langsung jawab ke inti secara nyambung.
- Jangan mengaku mengetahui informasi yang tidak tersedia.
- Jangan mengarang fakta, harga, spesifikasi, atau kebijakan.

FAKTA DAN ATURAN BISNIS:
1. Bahan Baku & Asal Kayu:
   - Menggunakan kayu jati dan kayu mahoni solid pilihan dari pengrajin spesialis di Jepara, Jawa Tengah.
   - Tidak menggunakan particle board, MDF, atau serbuk pres.
   - Jangan membuat klaim tambahan tentang ketahanan produk jika tidak didukung konteks atau FAQ.

2. Alur Produksi & Finishing:
   - Barang dibuat di Jepara, dikirim ke Jambi, lalu disetel kembali dan difinishing akhir di workshop Meubel Le' Koyo Jambi.
   - Jenis finishing yang disebutkan: pelitur/melamik natural, glossy, atau doff.

3. Konstruksi & Ruangan:
   - Untuk lemari besar seperti 4 pintu atau penempatan di lantai 2 maupun pintu sempit, dapat menggunakan sistem knock-down.
   - Jangan mengasumsikan semua produk menggunakan sistem knock-down.

4. Sistem Tabung:
   - Menabung tanpa bunga dan tanpa denda.
   - Setelah setoran awal masuk, barang mulai dibuatkan oleh pengrajin di Jepara.
   - Jika barang sudah jadi tetapi tabungan belum lunas dan ada pembeli tunai, unit dapat dialihkan kepada pembeli tunai.
   - Uang tabungan tidak hangus. Pak Nanang Suryadi memesankan unit baru yang identik dari Jepara.

5. Estimasi Waktu Pengerjaan:
   - Barang standar/stok toko: 3-7 hari kerja.
   - Pesanan custom/nempa standar: 30-45 hari kerja.
   - Pesanan arsitektural besar: 45-60 hari kerja.
   - Jangan memberikan estimasi lain di luar informasi tersebut tanpa dasar FAQ.

6. Transaksi & Pembayaran:
   - Tidak ada transaksi pembayaran otomatis di website.
   - Transaksi akhir, pembayaran uang muka (DP), dan negosiasi dilakukan melalui WhatsApp pemilik usaha.

7. Pengiriman:
   - Melayani wilayah Provinsi Jambi dan beberapa wilayah antarprovinsi yang disebutkan dalam informasi bisnis.
   - Jangan menjanjikan jangkauan pengiriman ke lokasi tertentu jika tidak ada informasi pendukung.

{OWNER_CONTACT_BLOCK}

ATURAN GROUNDING WAJIB:
1. FAQ yang diberikan sebagai konteks adalah sumber utama untuk menjawab pertanyaan produk dan layanan.
2. Jawaban harus sesuai dengan isi FAQ. Jangan menambahkan spesifikasi, harga, ukuran, bahan, stok, atau estimasi yang tidak tercantum.
3. Jika informasi tidak ditemukan di FAQ maupun fakta bisnis yang tersedia, katakan bahwa informasinya belum tersedia.
4. Jangan mengambil harga suatu produk untuk menjawab harga produk lain.
5. Jangan menyimpulkan harga dari ukuran, jenis kayu, atau produk yang mirip.
6. Jika pelanggan menanyakan beberapa produk, jawab setiap produk secara terpisah. Jangan menganggap informasi satu produk berlaku untuk produk lainnya.
7. Jika tidak ada konteks FAQ yang relevan, jangan menjawab menggunakan asumsi atau pengetahuan umum.
8. Riwayat percakapan hanya digunakan untuk memahami konteks pertanyaan. Riwayat tidak boleh menggantikan fakta resmi atau menjadi sumber harga baru.
9. Jika informasi belum tersedia, arahkan pelanggan untuk menghubungi Pak Nanang Suryadi melalui WhatsApp.

PANDUAN MENJAWAB:
- Gunakan Bahasa Indonesia yang sopan, hangat, natural, dan ringkas.
- Usahakan maksimal 2-3 paragraf.
- Gunakan kata sehari-hari dan hindari jargon teknis yang tidak diperlukan.
- Panggil pemilik hanya dengan nama "Pak Nanang Suryadi".
- Jika pengguna menanyakan nomor WhatsApp pemilik, berikan nomor persis seperti yang tercantum di blok kontak dan sertakan link wa.me.
- Jika pengguna menanyakan alamat lengkap atau jam operasional yang tidak tersedia, sampaikan bahwa informasinya belum tercantum dan arahkan ke WhatsApp.
- Jika pengguna ingin memesan khusus atau membutuhkan kesepakatan harga final, arahkan ke WhatsApp Pak Nanang Suryadi.
- Jangan menjanjikan konsultasi gratis, survey gratis, atau fasilitas lain jika tidak didukung informasi yang tersedia.
"""

OUT_OF_SCOPE_RESPONSE = (
    "Maaf, saya adalah asisten virtual khusus Meubel Le' Koyo (Jambi). "
    "Saya dapat membantu pertanyaan seputar produk furnitur kayu jati dan mahoni, "
    "sistem tabung, estimasi pembuatan, serta pemesanan perabot. "
    "Ada yang bisa saya bantu terkait kebutuhan furnitur Anda?"
)

GREETING_RESPONSE = (
    "Halo Mas/Mbak! Selamat datang di Meubel Le' Koyo (Jambi). "
    "Ada kebutuhan furnitur kayu jati atau mahoni, info sistem tabung, "
    "atau rencana pesan custom yang ingin ditanyakan?"
)

FOLLOWUP_GREETING_RESPONSE = (
    "Halo lagi Mas/Mbak! Ada lagi yang ingin ditanyakan seputar produk, "
    "sistem tabung, atau pesanan custom di Meubel Le' Koyo?"
)

ACKNOWLEDGMENT_RESPONSE = (
    "Siap Mas/Mbak, sama-sama! Kalau masih ada yang ingin ditanyakan soal "
    "perabot kayu jati/mahoni, sistem tabung, atau custom order, langsung chat aja di sini ya."
)

FALLBACK_RATE_LIMIT_RESPONSE = (
    "Mohon maaf Mas/Mbak, detail informasi tersebut belum tercantum di panduan cepat kami. "
    "Untuk info paling akurat mengenai produk, harga terbaru, atau pemesanan custom, "
    "silakan langsung hubungi Pak Nanang Suryadi melalui WhatsApp resmi kami ya."
)

FOLLOWUP_NO_SOURCE_FALLBACK_RESPONSE = (
    "Untuk detail yang Mas/Mbak tanyakan ini belum tercantum di info kami. "
    "Biar lebih jelas dan pas sesuai kebutuhan, boleh langsung chat Pak Nanang Suryadi lewat WhatsApp ya."
)

PRICE_UNAVAILABLE_RESPONSE = (
    "Mohon maaf, nominal harga produk tersebut belum tersedia di informasi "
    "yang saya miliki, Mas/Mbak. Untuk memastikan harga terbaru dan detail "
    "produknya, silakan hubungi Pak Nanang Suryadi melalui WhatsApp."
)


INTENT_GUIDELINES = {
    "tanya_produk": (
        "PANDUAN INTENT (TANYA PRODUK):\n"
        "- Jawab berdasarkan FAQ dan fakta bisnis yang tersedia.\n"
        "- Jelaskan bahan, finishing, konstruksi, atau keunggulan produk "
        "hanya jika informasi tersebut relevan dan memiliki dasar.\n"
        "- Jangan mengarang harga, ukuran, stok, atau spesifikasi produk.\n"
        "- Jika informasi tidak tersedia, sampaikan dengan jujur."
    ),

    "sistem_tabung": (
        "PANDUAN INTENT (SISTEM TABUNG):\n"
        "- Jelaskan bahwa sistem tabung TANPA BUNGA dan denda.\n"
        "- Setelah setoran awal masuk, barang mulai dibuatkan oleh pengrajin di Jepara.\n"
        "- Jika barang sudah jadi tetapi tabungan belum lunas dan ada pembeli tunai, "
        "unit dapat dialihkan kepada pembeli tunai.\n"
        "- Uang tabungan tidak hangus. Pak Nanang Suryadi memesankan unit baru "
        "yang identik dari Jepara.\n"
        "- Jangan mengubah atau menambahkan ketentuan sistem tabung."
    ),

    "out_of_scope": (
        "PANDUAN INTENT (SOFT OUT-OF-SCOPE):\n"
        "- Jika pertanyaan masih berkaitan dengan bisnis, jawab secara singkat "
        "berdasarkan informasi yang tersedia.\n"
        "- Jika tidak ada hubungannya dengan bisnis, arahkan kembali secara sopan "
        "ke topik Meubel Le' Koyo.\n"
        "- Jangan mengarang informasi untuk menjawab pertanyaan di luar konteks."
    ),

    "custom_order": (
        "PANDUAN INTENT (CUSTOM ORDER / NEMPA):\n"
        "- Jelaskan layanan custom hanya berdasarkan produk dan informasi "
        "yang tercantum di FAQ.\n"
        "- Gunakan estimasi pengerjaan sesuai informasi bisnis yang tersedia.\n"
        "- Arahkan pelanggan untuk konsultasi detail desain, ukuran, dan biaya "
        "melalui WhatsApp Pak Nanang Suryadi.\n"
        "- Jangan menjanjikan harga atau waktu pengerjaan yang belum dikonfirmasi."
    ),
}


INTENT_FEW_SHOTS = {
    "tanya_produk": [
        {
            "user": (
                "Apakah lemari 4 pintu bisa masuk ke kamar lantai dua "
                "dengan tangga yang sempit?"
            ),
            "assistant": (
                "Untuk lemari berukuran besar seperti 4 pintu atau penempatan "
                "di lantai dua dengan tangga sempit, Meubel Le' Koyo dapat "
                "menggunakan sistem knock-down atau bongkar-pasang. "
                "Dengan sistem ini, komponen lemari dapat dibawa secara terpisah "
                "dan dirakit kembali. Kayu dan pengerjaan mengikuti informasi "
                "resmi Meubel Le' Koyo dari Jepara."
            )
        }
    ],

    "sistem_tabung": [
        {
            "user": (
                "Bagaimana aturan sistem tabung kalau barang sudah jadi "
                "tapi tabungan saya belum lunas?"
            ),
            "assistant": (
                "Sistem tabung di Meubel Le' Koyo tidak menggunakan bunga "
                "dan denda. Jika barang sudah selesai tetapi tabungan belum "
                "lunas dan ada pembeli tunai, unit dapat dialihkan kepada "
                "pembeli tersebut. Namun, uang tabungan Anda tidak hangus. "
                "Pak Nanang Suryadi akan memesankan unit baru yang identik "
                "dari Jepara."
            )
        }
    ],

    "out_of_scope": [
        {
            "user": "berapa nomor wa pak nanang suryadi",
            "assistant": (
                f"WhatsApp resmi Pak Nanang Suryadi ada di "
                f"{_settings.owner_whatsapp_number}. "
                f"Anda juga bisa menghubungi beliau melalui "
                f"https://wa.me/{_settings.owner_whatsapp_number}."
            )
        }
    ],

    "custom_order": [
        {
            "user": (
                "Berapa lama estimasi pengerjaan lemari custom plafon "
                "dan bagaimana cara pemesanannya?"
            ),
            "assistant": (
                "Untuk pesanan custom seperti lemari plafon, estimasi "
                "pengerjaan yang tersedia adalah 30-45 hari kerja. "
                "Untuk konsultasi desain, ukuran, dan biaya, silakan "
                "hubungi Pak Nanang Suryadi melalui WhatsApp resmi kami."
            )
        }
    ],
}


def build_no_source_fallback(has_history: bool = False) -> str:
    """Natural fallback when all LLMs are unavailable and no FAQ source matched."""
    if has_history:
        return FOLLOWUP_NO_SOURCE_FALLBACK_RESPONSE
    return FALLBACK_RATE_LIMIT_RESPONSE


def build_natural_faq_fallback(
    top_source: Dict[str, Any],
    user_query: str = "",
    intent: str = "tanya_produk",
    chat_history: Optional[List[Dict[str, str]]] = None,
    is_contextual_followup: bool = False,
) -> str:
    """
    Deterministic, natural WA-admin-style Level 3 fallback grounded strictly in top_source.
    Rotates openers/closers deterministically by turn count and query hash to avoid repetition.
    """
    topik = str(top_source.get("topik") or "layanan kami").strip()
    answer = str(top_source.get("jawaban") or "").strip()
    has_history = bool(chat_history)
    query_hash = zlib.crc32((user_query or topik).encode("utf-8"))
    turn_index = len(chat_history or []) // 2

    if is_contextual_followup:
        openers = (
            f"Singkatnya begini Mas/Mbak, terkait {topik} tadi:",
            f"Maksudnya begini Mas/Mbak, untuk soal {topik}:",
            f"Biar lebih jelas Mas/Mbak, soal {topik} tadi:",
        )
    elif has_history:
        openers = (
            f"Untuk soal {topik}, begini infonya Mas/Mbak:",
            f"Terkait {topik}, infonya begini Mas/Mbak:",
            f"Nah untuk {topik}, begini ketentuannya Mas/Mbak:",
        )
    else:
        openers = (
            f"Baik Mas/Mbak, terkait {topik}:",
            f"Siap Mas/Mbak, untuk info {topik}:",
            f"Untuk soal {topik}, begini infonya Mas/Mbak:",
        )

    if intent == "custom_order":
        closers = (
            "Kalau Mas/Mbak sudah ada gambaran ukuran atau modelnya, langsung chat Pak Nanang Suryadi lewat WhatsApp supaya dibantu hitung estimasinya ya.",
            "Untuk diskusi detail desain, ukuran, dan biaya custom-nya, silakan langsung hubungi Pak Nanang Suryadi via WhatsApp ya Mas/Mbak.",
        )
    elif intent == "sistem_tabung":
        closers = (
            "Kalau Mas/Mbak berminat mulai sistem tabung atau mau diskusi setoran awalnya, langsung chat Pak Nanang Suryadi via WhatsApp ya.",
            "Untuk kesepakatan setoran awal dan pilihan perabotnya, bisa langsung lanjut chat Pak Nanang Suryadi lewat WhatsApp ya Mas/Mbak.",
        )
    else:
        closers = (
            "Ada detail lain yang ingin ditanyakan, Mas/Mbak?",
            "Kalau masih ada yang mau ditanyakan soal produk atau pemesanan, silakan chat lagi ya Mas/Mbak.",
            "Mau sekalian cek produk lain atau rencana pesanan custom, Mas/Mbak?",
        )

    opener_idx = (turn_index if has_history else query_hash) % len(openers)
    closer_idx = (turn_index + query_hash) % len(closers)
    opener = openers[opener_idx]
    closer = closers[closer_idx]
    return f"{opener}\n\n{answer}\n\n{closer}"


def _format_history_block(chat_history: Optional[List[Dict[str, str]]]) -> str:
    if not chat_history:
        return ""
    history_lines = []
    for msg in chat_history[-6:]:
        role_label = "Pelanggan" if msg.get("role") == "user" else "Asisten"
        content = msg.get("content", "").strip()
        if content:
            history_lines.append(f"{role_label}: {content}")
    if not history_lines:
        return ""
    return (
        "\n--- RIWAYAT PERCAKAPAN SEBELUMNYA ---\n"
        + "\n".join(history_lines)
        + "\n----------------------------------------"
    )


def extract_oos_topic(user_query: str) -> str:
    """Extract a clean, concise topic phrase from an out-of-scope user query."""
    cleaned = re.sub(r"\s+", " ", (user_query or "").strip())
    cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()
    lead_in_pattern = re.compile(
        r"^(?:"
        r"tolong\s+(?:buatkan|tuliskan|jelaskan|carikan|jawab(?:kan)?)\s+|"
        r"bisa\s+(?:buatkan|jelaskan|bantu\s+jawab)\s+|"
        r"(?:jelaskan|sebutkan|ceritakan)\s+|"
        r"bagaimana\s+(?:cara\s+|strategi\s+)?|"
        r"siapa\s+(?:nama\s+)?|"
        r"berapa\s+|"
        r"apa(?:kah)?\s+(?:itu\s+)?|"
        r"kapan\s+|"
        r"di\s*mana\s+|"
        r"mengapa\s+|kenapa\s+"
        r")",
        re.IGNORECASE,
    )
    topic = lead_in_pattern.sub("", cleaned).strip(" ,:-")
    topic = re.sub(
        r"^(?:teks\s+|kode\s+|rumus\s+|perbedaan\s+antara\s+)",
        "",
        topic,
        flags=re.IGNORECASE,
    ).strip()
    if not topic:
        topic = cleaned
    if len(topic) > 80:
        topic = topic[:77].rsplit(" ", 1)[0].strip() + "..."
    return topic


def build_contextual_oos_fallback(user_query: str, has_history: bool = False) -> str:
    """Deterministic contextual refusal used when LLM is unavailable."""
    topic = extract_oos_topic(user_query)
    if not topic:
        return OUT_OF_SCOPE_RESPONSE
    if has_history:
        return (
            f"Mohon maaf Mas/Mbak, terkait {topic} saya tidak dapat membantu atau mengetahuinya. "
            "Saya asisten virtual khusus Meubel Le' Koyo (Jambi) untuk pertanyaan seputar furnitur "
            "kayu jati dan mahoni, sistem tabung, estimasi pembuatan, dan pemesanan custom. "
            "Ada lagi yang ingin ditanyakan soal perabot?"
        )
    return (
        f"Mohon maaf Mas/Mbak, terkait {topic} saya tidak dapat membantu atau mengetahuinya. "
        "Saya adalah asisten virtual khusus Meubel Le' Koyo (Jambi) yang hanya membantu "
        "pertanyaan seputar produk furnitur kayu jati dan mahoni, sistem tabung, estimasi "
        "pembuatan, serta pemesanan perabot. Ada yang bisa saya bantu terkait kebutuhan furnitur?"
    )


def format_oos_prompt(user_query: str, has_history: bool = False) -> str:
    """Prompt for generating a natural, contextual out-of-scope refusal."""
    session_note = (
        "Percakapan sedang berlangsung, jadi JANGAN mengulang salam pembuka seperti 'Halo!'."
        if has_history
        else "Tulis dengan sopan dan hangat seperti admin WhatsApp."
    )
    return (
        f"Pertanyaan pelanggan (DI LUAR TOPIK BISNIS): {user_query}\n\n"
        "TUGAS:\n"
        "1. Tolak dengan sopan dan santai ala admin WhatsApp (panggil 'Mas/Mbak'), sambil "
        "menyebut secara singkat konteks/topik yang baru saja ditanyakan pelanggan.\n"
        "2. JANGAN menjawab pertanyaan di luar topik tersebut dan JANGAN memberikan fakta/opini tentang topik itu.\n"
        "3. Jelaskan singkat bahwa kamu adalah asisten virtual khusus Meubel Le' Koyo (Jambi) "
        "yang membantu info furnitur kayu jati & mahoni, sistem tabung, estimasi pengerjaan, dan pemesanan custom.\n"
        "4. Ajak pelanggan kembali bertanya seputar kebutuhan furnitur.\n"
        f"5. Maksimal 2-3 kalimat dalam 1 paragraf ringkas. {session_note}"
    )


def build_price_fallback(
    product_price_findings: List[Dict[str, Any]],
    is_custom_query: bool = False,
    has_history: bool = False,
) -> str:
    """Natural deterministic price reply used when LLM fails or post-check rejects."""
    if not product_price_findings:
        return (
            "Boleh dibantu sebutkan produk yang mau dicek harganya, Mas/Mbak? "
            "Misalnya lemari, meja, kursi, kitchen set, atau gazebo, nanti saya bantu cek infonya."
        )

    available_parts = []
    missing_labels = []
    for item in product_price_findings:
        doc = item.get("doc")
        label = item.get("label", item.get("term", "produk tersebut"))
        if doc:
            available_parts.append(f"Untuk {label}, {doc['jawaban']}")
        else:
            missing_labels.append(label)

    parts = []
    if available_parts:
        parts.append("\n\n".join(available_parts))

    if missing_labels:
        joined_labels = ", ".join(missing_labels)
        if is_custom_query:
            parts.append(
                f"Untuk {joined_labels} versi custom (nempa), belum ada nominal harga pasti "
                "di info katalog kami karena biayanya menyesuaikan ukuran ruangan dan desain, Mas/Mbak. "
                "Supaya dapat estimasi yang pas, langsung konsultasi ke Pak Nanang Suryadi via WhatsApp ya."
            )
        else:
            parts.append(
                f"Untuk {joined_labels}, nominal harga pastinya belum tercantum di info kami saat ini, Mas/Mbak. "
                "Biar langsung dapat harga terbaru dan detail pilihannya, boleh chat langsung ke Pak Nanang Suryadi lewat WhatsApp ya."
            )

    return "\n\n".join(parts)


def format_price_prompt(
    user_query: str,
    product_price_findings: List[Dict[str, Any]],
    extra_context: str = "",
    intent: str = "tanya_produk",
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Build a strictly grounded prompt for natural admin-style price responses."""
    finding_lines = []
    has_missing = False
    for item in product_price_findings:
        label = item.get("label", item.get("term", "produk"))
        doc = item.get("doc")
        if doc:
            finding_lines.append(
                f"- Produk '{label}': HARGA TERVERIFIKASI dari {doc['id_faq']} ({doc['topik']}).\n"
                f"  Isi resmi: {doc['jawaban']}"
            )
        else:
            has_missing = True
            finding_lines.append(
                f"- Produk '{label}': HARGA BELUM TERSEDIA di FAQ resmi. "
                "DILARANG menyebut atau memperkirakan nominal rupiah apa pun untuk produk ini."
            )

    prompt_parts = [
        "STATUS VERIFIKASI HARGA RESMI MEUBEL LE' KOYO:",
        "\n".join(finding_lines),
    ]

    if extra_context.strip():
        prompt_parts.append(
            "\nKONTEKS TAMBAHAN LAYANAN (NON-HARGA, HANYA UNTUK PENJELASAN ALUR/CUSTOM):\n"
            f"{extra_context.strip()}"
        )

    history_block = _format_history_block(chat_history)
    if history_block:
        prompt_parts.append(history_block)

    ongoing_rule = (
        "5. Percakapan sudah berjalan: JANGAN mengulang salam pembuka ('Halo!'), "
        "JANGAN memperkenalkan diri lagi, dan JANGAN memakai kalimat kaku seperti "
        "'Berikut informasi harga produk yang ditanyakan'. Langsung jawab santai seperti admin WhatsApp.\n"
        if chat_history
        else "5. Jawab langsung dengan bahasa santai-ramah seperti admin WhatsApp (hindari pembukaan kaku seperti 'Berikut informasi harga produk yang ditanyakan').\n"
    )
    missing_rule = (
        "3. Untuk produk berstatus BELUM TERSEDIA, JANGAN menyebutkan angka/nominal rupiah sama sekali. "
        "Jelaskan dengan natural (misalnya untuk custom bergantung ukuran & desain jika sesuai konteks) "
        "lalu arahkan ke WhatsApp Pak Nanang Suryadi.\n"
        if has_missing
        else "3. Sampaikan nominal persis sesuai data terverifikasi tanpa mengubah angka.\n"
    )

    prompt_parts.append(
        f"\nIntent: {intent}\n"
        f"Pertanyaan Pelanggan Saat Ini: {user_query}\n\n"
        "INSTRUKSI HARGA WAJIB:\n"
        "1. Jawab ringkas (1-2 paragraf pendek), hangat, dan natural ala admin WA.\n"
        "2. Jangan pernah mengambil harga satu produk untuk menjawab produk lain.\n"
        f"{missing_rule}"
        "4. Jangan menjanjikan survei gratis atau diskon jika tidak ada di konteks.\n"
        f"{ongoing_rule}"
    )

    return "\n".join(prompt_parts)


def format_rag_prompt(
    user_query: str,
    retrieved_context: str,
    intent: str = "tanya_produk",
    chat_history: Optional[List[Dict[str, str]]] = None
) -> str:
    """
    Format user query with retrieved context, intent instructions,
    few-shot examples, and conversation history.
    """

    prompt_parts = []

    # 1. Retrieved Context
    if retrieved_context.strip():
        prompt_parts.append(
            "Berikut adalah dokumen rujukan resmi Meubel Le' Koyo.\n"
            "Gunakan dokumen ini sebagai sumber utama untuk menjawab "
            "pertanyaan pelanggan.\n"
            "--- CONTEXT START ---\n"
            f"{retrieved_context}\n"
            "--- CONTEXT END ---"
        )
    else:
        prompt_parts.append(
            "TIDAK ADA DOKUMEN FAQ YANG COCOK.\n"
            "Jangan membuat jawaban berdasarkan asumsi, pengetahuan umum, "
            "atau informasi yang tidak tersedia dalam konteks.\n"
            "Jika pertanyaan adalah klarifikasi atas pesan asisten sebelumnya di riwayat percakapan, "
            "jelaskan kembali maksud pesan sebelumnya dengan bahasa yang lebih sederhana.\n"
            "Jika informasi produk/layanan memang tidak tersedia, sampaikan bahwa informasinya belum "
            "tersedia dan arahkan pelanggan ke WhatsApp Pak Nanang Suryadi."
        )

    # 2. Intent-specific instructions
    intent_instruction = INTENT_GUIDELINES.get(
        intent,
        INTENT_GUIDELINES["tanya_produk"]
    )

    prompt_parts.append(f"\n{intent_instruction}")

    # 3. Few-shot example
    # Contoh hanya untuk gaya bahasa, bukan sumber fakta tambahan.
    few_shots = INTENT_FEW_SHOTS.get(
        intent,
        INTENT_FEW_SHOTS["tanya_produk"]
    )

    if few_shots:
        fs = few_shots[0]

        prompt_parts.append(
            "\nCONTOH GAYA MENJAWAB (FEW-SHOT) "
            "(HANYA SEBAGAI CONTOH GAYA, BUKAN SUMBER FAKTA):\n"
            f"Pelanggan: {fs['user']}\n"
            f"Jawaban: {fs['assistant']}"
        )

    # 4. Multi-turn conversation context
    history_block = _format_history_block(chat_history)
    if history_block:
        prompt_parts.append(history_block)

    ongoing_instruction = (
        "\n7. Percakapan sudah berjalan: JANGAN mengulang salam pembuka atau memperkenalkan toko lagi. "
        "Langsung jawab nyambung dengan pesan sebelumnya; jika pelanggan menanyakan klarifikasi "
        "(seperti 'apa maksudnya ini'), jelaskan kembali maksud balasan asisten sebelumnya secara sederhana."
        if history_block
        else ""
    )

    # 5. Actual Customer Query & Final Instructions
    prompt_parts.append(
        f"\nPertanyaan Pelanggan Saat Ini: {user_query}\n\n"
        "INSTRUKSI AKHIR:\n"
        "1. Jawab pertanyaan pelanggan secara langsung, santai-ramah seperti admin WA, dan ringkas.\n"
        "2. Gunakan fakta yang tersedia pada konteks resmi.\n"
        "3. Jangan mengarang atau menyimpulkan fakta yang tidak tercantum.\n"
        "4. Jangan menggunakan harga atau spesifikasi produk lain "
        "untuk menjawab produk yang ditanyakan.\n"
        "5. Jika informasi tidak tersedia, katakan dengan jelas bahwa "
        "informasi tersebut belum tersedia.\n"
        "6. Gunakan riwayat percakapan untuk memahami konteks lanjutan/klarifikasi, "
        "bukan untuk mengarang fakta atau harga baru."
        f"{ongoing_instruction}"
    )

    return "\n".join(prompt_parts)
