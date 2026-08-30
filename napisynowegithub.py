import sys
import subprocess
import os
import re
import json
import threading
import time

import ollama
import psutil
import pysubs2

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QPushButton, QTextEdit, QProgressBar, QLabel,
    QMessageBox, QFileDialog,
)
from PyQt6.QtCore import pyqtSignal, QObject


# ─── KONFIGURACJA ─────────────────────────────────────────────────────────────
MODEL      = "hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q5_K_M"
BATCH_SIZE = 10    # sprawdzone: 7B GGUF zaczyna gubić numerację >12
MAX_LINE   = 37    # maks. znaków na linię ASS (standard Netflix PL)

# UWAGA na VRAM: Q5_K_M 7B ≈ 4.8 GB wag + ~0.5 GB KV cache przy ctx=4096
# Przy 5.5 GB VRAM num_ctx=4096 mieści się z ~200 MB zapasu.
GPU_OPTIONS = {
    "num_gpu":     99,       # wszystkie warstwy na GPU
    "num_thread":  4,
    "num_ctx":     4096,
    "num_predict": 512,      # limit tokentów — blokuje divagacje modelu
}

# Separator linii ASS — dosłowny backslash + N (dwa znaki).
# NIGDY nie pisz '\N' bez podwójnego backslasha — błąd w Pythonie 3.12+!
ASS_NL = '\\N'


# ─── PROMPTY ──────────────────────────────────────────────────────────────────
SYSTEM_BATCH = """Jesteś profesjonalnym tłumaczem seriali (EN→PL) piszącym napisy.

ZASADY:
• Tłumacz na naturalny, potoczny polski — nie tłumacz słowo po słowie.
• Oddaj emocje i styl postaci: gniew, ironia, czułość, sarkazm.
• Każda linia wejściowa = dokładnie JEDNA linia wyjściowa.
• Odpowiadaj WYŁĄCZNIE w formacie (bez wstępów, komentarzy, cudzysłowów):
  1. przetłumaczona linia
  2. przetłumaczona linia
  (itd.)

PRZYKŁADY:
  EN: What on earth are you doing?!   → PL: Co ty, do licha, wyprawiasz?!
  EN: He's a no-talent!               → PL: To beztalencie!
  EN: I don't stand a chance.         → PL: Nie mam żadnych szans.
  EN: Leave me alone!                 → PL: Zostaw mnie w spokoju!
  EN: I merely got caught up in it.   → PL: Po prostu się w to wciągnęłam."""

SYSTEM_SINGLE = """Jesteś profesjonalnym tłumaczem seriali (EN→PL).
Przetłumacz podaną linię na naturalny, potoczny język polski.
Zachowaj emocje i styl. Odpowiedz WYŁĄCZNIE przetłumaczonym tekstem.
Zakaz: cudzysłowów, nawiasów, komentarzy, wstępów."""

SYSTEM_CONTEXT = """Jesteś profesjonalnym tłumaczem seriali (EN→PL).
Tłumaczysz JEDNĄ linię napisu. Masz dostęp do kontekstu sceny.
Użyj kontekstu żeby poprawnie oddać sens i ton wypowiedzi.
Odpowiedz WYŁĄCZNIE przetłumaczonym tekstem — jedno zdanie po polsku."""


# ─── OBSŁUGA TAGÓW ASS ────────────────────────────────────────────────────────
def split_leading_tags(text: str) -> tuple[str, str]:
    """
    Oddziela blok {tagów} na POCZĄTKU tekstu od właściwej treści.
    Zwraca (leading_tags_string, rest).
    Tagi środkowe (np. {\\i1}słowo{\\i0}) są obsługiwane osobno.
    """
    m = re.match(r'^(\{[^}]*\})+', text)
    return (m.group(0), text[m.end():]) if m else ("", text)


def prepare_for_ai(raw_text: str) -> tuple[str, str]:
    """
    Przygotowuje tekst eventu ASS do tłumaczenia.

    Zwraca (leading_tags, clean_text).

    • leading_tags: zachowane dosłownie (pozycja, styl, fonty)
    • clean_text:   bez ŻADNYCH {tagów}, bez ASS_NL, bez nadmiarowych spacji

    DLACZEGO usuwamy inline {tagi} zamiast je zastępować [TAGn]:
    Model regularnie halucynuje [TAG1] nawet gdy ich NIE MA w oryginale,
    a nieodtworzone placeholdery przeciekają wprost do napisów.
    Utrata np. {\\i1}słowo{\\i0} jest akceptowalnym kosztem w zamian za
    brak artefaktów w ~100% tłumaczeń.
    """
    leading, rest = split_leading_tags(raw_text)
    # Usuń WSZYSTKIE inline {tagi} — nie wysyłamy żadnych do modelu
    clean = re.sub(r'\{[^}]*\}', '', rest)
    # ASS_NL = '\\N' (backslash + N) → zamień na spację przed tłumaczeniem
    clean = clean.replace(ASS_NL, ' ')
    # Na wszelki wypadek usuń też małe \n
    clean = clean.replace('\\n', ' ')
    clean = re.sub(r'\s+', ' ', clean).strip()
    return leading, clean


def clean_model_output(text: str) -> str:
    """
    Czyści odpowiedź modelu z artefaktów.
    Usuwa: [TAG1], [FAQ2], [PL:], cudzysłowy otaczające całość.
    """
    # Usuń wszelkie [XYZn] — halucynacje placeholderów
    text = re.sub(r'\[[A-Za-z]{1,6}\d+\]', '', text)
    # Usuń prefiks "PL:", "Polski:", "Tłumaczenie:" itp.
    text = re.sub(
        r'^(PL|Polski|Tłumaczenie|Translation)\s*[:\-]\s*',
        '', text, flags=re.IGNORECASE
    )
    # Usuń otaczające cudzysłowy
    text = re.sub(r'^[„"\'"](.+)[„"\'"]$', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()


def rebuild_text(leading: str, translated: str) -> str:
    """Składa finalny tekst ASS: wiodące tagi + przetłumaczony tekst."""
    return leading + clean_model_output(translated)


# ─── ŁAMANIE LINII ASS ────────────────────────────────────────────────────────
def add_linebreak(text: str) -> str:
    """
    Wstawia ASS_NL ('\\N') dla linii dłuższych niż MAX_LINE.
    Szuka optymalnego miejsca: po interpunkcji lub przed spójnikiem.
    """
    # Upewnij się że wejście jest czyste (brak starych ASS_NL)
    text = text.replace(ASS_NL, ' ').replace('\\n', ' ')
    text = re.sub(r'\s+', ' ', text).strip()

    if len(text) <= MAX_LINE:
        return text

    words = text.split()
    if len(words) < 2:
        return text

    spojniki = {
        "i", "a", "ale", "lecz", "bo", "że", "czy", "gdy", "jeśli",
        "więc", "jednak", "chociaż", "po", "do", "ze", "na", "to",
        "jak", "który", "która", "które", "za", "przy", "od", "przez"
    }

    best: tuple | None = None
    best_score = 99999

    for i in range(1, len(words)):
        left  = " ".join(words[:i])
        right = " ".join(words[i:])
        if len(left) > MAX_LINE or len(right) > MAX_LINE:
            continue
        score = abs(len(left) - len(right))
        if words[i - 1].endswith((".", "!", "?", ",")):
            score -= 6
        if words[i].lower() in spojniki:
            score -= 3
        if score < best_score:
            best_score = score
            best = (left, right)

    if best:
        # Używamy stałej ASS_NL = '\\N' — nie pisz tu bezpośrednio '\N'!
        return best[0] + ASS_NL + best[1]

    # Twardy fallback: znajdź ostatnią spację przed MAX_LINE
    mid = text.rfind(' ', 0, MAX_LINE)
    if mid > 0:
        return text[:mid] + ASS_NL + text[mid + 1:]
    return text


# ─── OCENA JAKOŚCI TŁUMACZENIA ────────────────────────────────────────────────
def is_bad(original: str, translated) -> bool:
    """
    Zwraca True jeśli tłumaczenie jest złe (do ponowienia).

    POPRAWIONY algorytm (stary błędnie liczył polskie słowa jako angielskie):

    1. None / puste / za krótkie          → złe
    2. Polskie znaki diakrytyczne obecne  → zdecydowanie polskie → dobre
    3. ≤ 2 słowa bez diacrytków          → imiona/okrzyki → dobre
    4. Identyczne z oryginałem            → nieprzetłumaczone → złe
    5. > 55% angielskich słów z oryginału nadal w tłumaczeniu → złe
    """
    if translated is None:
        return True

    t = clean_model_output(str(translated))

    if len(t) < 2:
        return True

    # Krok 2: Polskie znaki diakrytyczne = na pewno polskie
    if re.search(r'[ąęóśźżćńłĄĘÓŚŹŻĆŃŁ]', t):
        return False

    # Krok 3: Krótkie linie bez diacrytków (imiona, "Tak.", "Ała!" itp.)
    if len(t.split()) <= 2:
        return False

    # Krok 4: Identyczne z oryginałem po usunięciu interpunkcji
    def strip_punct(s: str) -> str:
        return re.sub(r'[^\w\s]', '', s.lower()).strip()

    if strip_punct(t) == strip_punct(original):
        return True

    # Krok 5: Pokrycie angielskich słów z oryginału w tłumaczeniu
    # Szukamy słów 3+ liter TYLKO z alfabetu łacińskiego (bez polskich ogonków)
    orig_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', original.lower()))
    tr_words   = set(re.findall(r'\b[a-zA-Z]{3,}\b', t.lower()))

    if orig_words:
        overlap = len(orig_words & tr_words) / len(orig_words)
        if overlap > 0.55:
            # Ponad 55% angielskich słów z oryginału obecnych w "tłumaczeniu"
            return True

    return False


# ─── PARSOWANIE ODPOWIEDZI MODELU ────────────────────────────────────────────
def parse_batch_response(response: str, count: int) -> list:
    """
    Parsuje numerowaną odpowiedź modelu na listę tłumaczeń.

    Obsługuje formaty: "1. tekst" / "1: tekst" / "1) tekst"

    Kluczowe: linie bez numeru są dołączane do poprzedniego wpisu
    (model czasem łamie odpowiedź na kilka linii).
    """
    result: list     = [None] * count
    cur_idx: int     = -1
    cur_parts: list  = []

    def flush() -> None:
        if cur_idx < 0 or not cur_parts:
            return
        raw = clean_model_output(" ".join(cur_parts))
        if raw and 0 <= cur_idx < count:
            result[cur_idx] = raw

    for line in response.split('\n'):
        s = line.strip()
        if not s:
            continue
        m = re.match(r'^(\d+)\s*[.:\)]\s*(.*)', s)
        if m:
            flush()
            cur_idx   = int(m.group(1)) - 1
            cur_parts = [m.group(2).strip()] if m.group(2).strip() else []
        elif cur_idx >= 0:
            # Kontynuacja poprzedniej odpowiedzi (model złamał linię)
            cur_parts.append(s)

    flush()
    return result


# ─── TŁUMACZENIE ──────────────────────────────────────────────────────────────
def translate_batch(texts: list, attempt: int = 0) -> list:
    """Tłumaczy paczkę tekstów. Przy >35% None ponawia (max 2×)."""
    prompt = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    try:
        resp = ollama.generate(
            model=MODEL,
            system=SYSTEM_BATCH,
            prompt=f"Przetłumacz {len(texts)} linii:\n\n{prompt}",
            options={**GPU_OPTIONS, "temperature": 0.15 + attempt * 0.05},
        )
        result = parse_batch_response(resp.get("response", ""), len(texts))
        none_cnt = sum(1 for r in result if r is None)
        if none_cnt > len(texts) * 0.35 and attempt < 2:
            return translate_batch(texts, attempt + 1)
        return result
    except Exception as e:
        print(f"[batch/proba {attempt}] {e}")
        if attempt < 2:
            time.sleep(1)
            return translate_batch(texts, attempt + 1)
        return [None] * len(texts)


def translate_single(text: str) -> str | None:
    """Tłumaczy pojedynczą linię. Zwraca None przy niepowodzeniu."""
    for attempt in range(3):
        try:
            resp = ollama.generate(
                model=MODEL,
                system=SYSTEM_SINGLE,
                prompt=text,
                options={**GPU_OPTIONS, "temperature": 0.1 + attempt * 0.05},
            )
            out = clean_model_output(resp.get("response", ""))
            if len(out) >= 2:
                return out
        except Exception as e:
            print(f"[single/proba {attempt}] {e}")
            time.sleep(0.5)
    return None


def translate_with_context(
    text: str,
    before: list[str],
    after: list[str],
) -> str | None:
    """
    Tłumaczy jedną linię korzystając z kontekstu otaczających dialogów.
    Kontekst powinien zawierać AKTUALNE teksty zdarzeń (PL jeśli przetłumaczone,
    EN jeśli nie). Pomaga modelowi z sensem i tonem wypowiedzi.
    """
    ctx_parts = []
    if before:
        ctx_parts.append("Poprzednie napisy (kontekst):")
        ctx_parts.extend(f"  • {b}" for b in before if b)
        ctx_parts.append("")
    ctx_parts.append(f"→ PRZETŁUMACZ NA POLSKI: {text}")
    if after:
        ctx_parts.append("")
        ctx_parts.append("Następne napisy (kontekst):")
        ctx_parts.extend(f"  • {a}" for a in after if a)

    prompt = "\n".join(ctx_parts)

    for attempt in range(3):
        try:
            resp = ollama.generate(
                model=MODEL,
                system=SYSTEM_CONTEXT,
                prompt=prompt,
                options={**GPU_OPTIONS, "temperature": 0.15 + attempt * 0.05},
            )
            out = resp.get("response", "").strip()
            # Model czasem powtarza kontekst — bierz ostatnią niepustą linię
            lines = [l.strip() for l in out.split('\n') if l.strip()]
            if lines:
                out = lines[-1]
            out = clean_model_output(out)
            if len(out) >= 2:
                return out
        except Exception as e:
            print(f"[ctx/proba {attempt}] {e}")
            time.sleep(0.5)
    return None


# ─── WYODRĘBNIANIE NAPISÓW Z MKV ──────────────────────────────────────────────
def extract_ass_from_mkv(mkv_path: str) -> str | None:
    """Wyodrębnia pierwszą ścieżkę napisów z MKV do .tmp.ass."""
    try:
        probe = subprocess.run(
            ["mkvmerge", "-J", mkv_path],
            capture_output=True, text=True, timeout=30,
        )
        data = json.loads(probe.stdout)
    except Exception as e:
        print(f"[mkvmerge probe] {e}")
        return None

    track_id = next(
        (t["id"] for t in data.get("tracks", []) if t["type"] == "subtitles"),
        None,
    )
    if track_id is None:
        return None

    ass_path = mkv_path + ".tmp.ass"
    res = subprocess.run(
        ["mkvextract", "tracks", mkv_path, f"{track_id}:{ass_path}"],
        capture_output=True, timeout=60,
    )
    return ass_path if (res.returncode == 0 and os.path.exists(ass_path)) else None


def get_readable_text(ev) -> str:
    """Zwraca czytelny tekst eventu (bez tagów, bez ASS_NL) dla kontekstu."""
    _, clean = prepare_for_ai(ev.text)
    return clean


# ─── SYGNAŁY (wątek → GUI) ────────────────────────────────────────────────────
class Signals(QObject):
    progress = pyqtSignal(float)   # 0.0 – 1.0
    log      = pyqtSignal(str)
    status   = pyqtSignal(str)
    finished = pyqtSignal(str)     # komunikat końcowy


# ─── APLIKACJA ────────────────────────────────────────────────────────────────
class TranslatorApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bielik Translator v3")
        self.setGeometry(100, 100, 900, 700)
        self.sig = Signals()
        self._build_ui()
        self.sig.progress.connect(lambda v: self.pb.setValue(int(v * 100)))
        self.sig.log.connect(self.log_box.append)
        self.sig.status.connect(self.status_lbl.setText)
        self.sig.finished.connect(self._on_done)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setSpacing(6)

        self.btn = QPushButton("▶  WYBIERZ PLIKI MKV I TŁUMACZ")
        self.btn.setFixedHeight(48)
        self.btn.setStyleSheet("font-size:14px; font-weight:bold;")
        self.btn.clicked.connect(self._start)
        lay.addWidget(self.btn)

        self.pb = QProgressBar()
        self.pb.setRange(0, 100)
        lay.addWidget(self.pb)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            "background:#111; color:#00e676; "
            "font-family:Consolas,monospace; font-size:12px;"
        )
        lay.addWidget(self.log_box)

        self.status_lbl = QLabel("Gotowy")
        self.status_lbl.setStyleSheet("color:#aaa; font-size:11px;")
        lay.addWidget(self.status_lbl)

    def _start(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Wybierz pliki MKV", "", "MKV (*.mkv)"
        )
        if not files:
            return
        self.btn.setEnabled(False)
        self.log_box.clear()
        self.pb.setValue(0)
        threading.Thread(target=self._worker, args=(files,), daemon=True).start()

    def _on_done(self, msg: str) -> None:
        self.btn.setEnabled(True)
        self.sig.status.emit("Gotowy")
        QMessageBox.information(self, "Zakończono", msg)

    # ─── WORKER ───────────────────────────────────────────────────────────────
    def _worker(self, files: list) -> None:
        grand_ok = grand_rescued = grand_fail = grand_total = 0

        for fpath in files:
            name = os.path.basename(fpath)
            self.sig.log.emit(f"\n🎬  {name}")
            self.sig.progress.emit(0.0)

            # 1. Wyodrębnij ASS z MKV
            ass = extract_ass_from_mkv(fpath)
            if not ass:
                self.sig.log.emit("  ❌  Brak ścieżki napisów w pliku.")
                continue

            # 2. Wczytaj ASS (pysubs2 zachowuje ASS_NL jako dosłowny \\N)
            try:
                subs = pysubs2.load(ass, encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    subs = pysubs2.load(ass, encoding="utf-8-sig")
                except Exception as e:
                    self.sig.log.emit(f"  ❌  Wczytanie ASS: {e}")
                    os.remove(ass)
                    continue

            dialogues = [e for e in subs if e.type == "Dialogue"]
            n = len(dialogues)
            grand_total += n

            self.sig.log.emit(
                f"  ℹ  Dialogów: {n}  |  Batch: {BATCH_SIZE}  |  "
                f"2-przebieg dla błędów"
            )
            if n == 0:
                os.remove(ass)
                continue

            # ─── PRZEBIEG 1: batch + single fallback ──────────────────────
            # Budujemy kolejkę — przechowujemy indeks w `dialogues`
            # żeby mieć dostęp do kontekstu w 2. przebiegu.
            q_clean:   list[str]  = []
            q_events:  list       = []
            q_leading: list[str]  = []
            q_ev_idx:  list[int]  = []   # indeks w liście dialogues

            for idx, ev in enumerate(dialogues):
                leading, clean = prepare_for_ai(ev.text)
                if not clean:
                    continue
                q_clean.append(clean)
                q_events.append(ev)
                q_leading.append(leading)
                q_ev_idx.append(idx)

            total_q   = len(q_clean)
            processed = 0
            ok_cnt    = 0
            t0        = time.time()

            # Lista nieudanych linii do 2. przebiegu
            failed: list[dict] = []

            for b0 in range(0, total_q, BATCH_SIZE):
                b1 = min(b0 + BATCH_SIZE, total_q)

                b_texts   = q_clean[b0:b1]
                b_events  = q_events[b0:b1]
                b_leading = q_leading[b0:b1]
                b_ev_idx  = q_ev_idx[b0:b1]

                results = translate_batch(b_texts)

                for ev_obj, tr, orig, lead, ev_idx in zip(
                    b_events, results, b_texts, b_leading, b_ev_idx
                ):
                    # Fallback 1: pojedyncze tłumaczenie
                    if is_bad(orig, tr):
                        tr = translate_single(orig)

                    if is_bad(orig, tr):
                        # Zaplanuj 2. przebieg
                        failed.append({
                            "ev":     ev_obj,
                            "ev_idx": ev_idx,
                            "orig":   orig,
                            "lead":   lead,
                        })
                    else:
                        ev_obj.text = rebuild_text(lead, add_linebreak(str(tr)))
                        ok_cnt += 1

                processed += len(b_texts)

                # Postęp paska: przebieg 1 zajmuje 0–60% paska
                self.sig.progress.emit(0.6 * processed / max(total_q, 1))

                elapsed = time.time() - t0
                if processed > 0 and processed < total_q:
                    rem = (elapsed / processed) * (total_q - processed)
                    self.sig.status.emit(
                        f"Przebieg 1: {processed}/{total_q}  "
                        f"ETA: {int(rem // 60)}m {int(rem % 60)}s  "
                        f"RAM: {psutil.virtual_memory().percent:.0f}%"
                    )

            # ─── ZAPIS PLIKU TYMCZASOWEGO Z NIEUDANYMI LINIAMI ────────────
            rescued_cnt = 0

            if failed:
                failures_path = ass + ".failed.json"

                # Zbuduj strukturę z kontekstem dla każdej nieudanej linii
                failures_data: list[dict] = []
                for item in failed:
                    ei = item["ev_idx"]
                    # Pobierz AKTUALNE teksty (już przetłumaczone jeśli się udało)
                    before_ctx = [
                        get_readable_text(dialogues[j])
                        for j in range(max(0, ei - 3), ei)
                        if dialogues[j].type == "Dialogue"
                        and get_readable_text(dialogues[j])
                    ]
                    after_ctx = [
                        get_readable_text(dialogues[j])
                        for j in range(ei + 1, min(n, ei + 4))
                        if dialogues[j].type == "Dialogue"
                        and get_readable_text(dialogues[j])
                    ]
                    failures_data.append({
                        "idx":    ei,
                        "orig":   item["orig"],
                        "before": before_ctx,
                        "after":  after_ctx,
                    })

                # Zapisz do pliku (zostawiamy do wglądu — nie usuwamy)
                try:
                    with open(failures_path, "w", encoding="utf-8") as f:
                        json.dump(failures_data, f, ensure_ascii=False, indent=2)
                    self.sig.log.emit(
                        f"  📋  Nieudane ({len(failed)} linii) → "
                        f"{os.path.basename(failures_path)}"
                    )
                except Exception as e:
                    self.sig.log.emit(f"  ⚠  Zapis failures.json: {e}")

                # ─── PRZEBIEG 2: tłumaczenie z kontekstem ─────────────────
                self.sig.log.emit("  🔄  Przebieg 2 (kontekst)…")

                for i2, (item, fd) in enumerate(zip(failed, failures_data)):
                    tr2 = translate_with_context(
                        fd["orig"], fd["before"], fd["after"]
                    )

                    # Postęp paska: przebieg 2 zajmuje 60–100%
                    self.sig.progress.emit(
                        0.6 + 0.4 * (i2 + 1) / len(failed)
                    )

                    if not is_bad(fd["orig"], tr2):
                        item["ev"].text = rebuild_text(
                            item["lead"],
                            add_linebreak(str(tr2)),
                        )
                        rescued_cnt += 1
                    else:
                        self.sig.log.emit(
                            f"    ⚠  Zostaje EN: {fd['orig'][:60]}"
                        )

                self.sig.log.emit(
                    f"  ✅  Uratowane w przeb. 2: "
                    f"{rescued_cnt}/{len(failed)}"
                )
            else:
                # Przesuń pasek do 100% jeśli nie ma 2. przebiegu
                self.sig.progress.emit(1.0)

            # ─── ZLICZ WYNIKI ─────────────────────────────────────────────
            file_ok   = ok_cnt + rescued_cnt
            file_fail = len(failed) - rescued_cnt
            grand_ok      += file_ok
            grand_rescued += rescued_cnt
            grand_fail    += file_fail

            # ─── ZAPISZ PRZETŁUMACZONY ASS ────────────────────────────────
            try:
                subs.save(ass, encoding="utf-8")
            except Exception as e:
                self.sig.log.emit(f"  ❌  Zapis ASS: {e}")
                os.remove(ass)
                continue

            # ─── SCAL Z MKV ───────────────────────────────────────────────
            out = fpath.replace(".mkv", "_PL.mkv")
            mux = subprocess.run(
                [
                    "mkvmerge", "-o", out,
                    "--no-subtitles", fpath,
                    "--language",   "0:pol",
                    "--track-name", "0:Polski [Bielik AI]",
                    ass,
                ],
                capture_output=True,
            )

            if mux.returncode == 0:
                mb = os.path.getsize(out) / 1_048_576
                self.sig.log.emit(
                    f"  ✅  → {os.path.basename(out)} ({mb:.1f} MB)  "
                    f"OK: {file_ok}  EN: {file_fail}"
                )
            else:
                err = mux.stderr.decode(errors="replace")[:300]
                self.sig.log.emit(f"  ❌  mkvmerge: {err}")

            # ─── USUŃ PLIK TYMCZASOWY ASS ─────────────────────────────────
            try:
                os.remove(ass)
            except Exception:
                pass

        # ─── PODSUMOWANIE ─────────────────────────────────────────────────
        summary = (
            f"Zakończono!\n\n"
            f"✅  Przetłumaczone:       {grand_ok}\n"
            f"🔄  Uratowane (2. przeb): {grand_rescued}\n"
            f"⚠️  Zostały po angielsku: {grand_fail}\n"
            f"📝  Razem linii:          {grand_total}"
        )
        self.sig.log.emit(
            f"\n{'─' * 60}\n"
            f"OK: {grand_ok}  |  Uratowane: {grand_rescued}  |  "
            f"EN: {grand_fail}  |  Razem: {grand_total}"
        )
        self.sig.finished.emit(summary)


# ─── START ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = TranslatorApp()
    win.show()
    sys.exit(app.exec())
