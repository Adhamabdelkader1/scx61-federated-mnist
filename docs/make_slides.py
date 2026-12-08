"""Regenerate docs/slides.pdf - the 10-slide deck, following the brief's outline.

Anything that has not been measured yet says so on the slide. Replace a "not
measured yet" line only with a value from a real run: a deck with invented
numbers is worse than a deck with gaps.
"""
from pathlib import Path

from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "slides.pdf"
W, H = landscape((33.87 * cm, 19.05 * cm))  # 16:9

SLIDES = [
    ("Federated learning on handwritten digits", [
        "FedAvg across 5 non-IID MNIST clients on a 3-node MPI cluster",
        "",
        "Team MPI Ay7aga - SCx61 Distributed Computing",
        "BFCAI, Benha University - Fall 2026",
        "",
        "Result: the model is verified against the serial oracle - make test prints PASS",
        "Speedup is not measured yet: it comes from make bench on the cluster.",
    ]),
    ("The problem", [
        "The data cannot move: it is private, regulated, or too big to centralise.",
        "So the training has to happen where the data already is.",
        "",
        "The clients are not alike: each one holds only 2-3 of the 10 digits.",
        "And in any round, only some of them are available.",
        "",
        "A naive implementation deadlocks the first time a client is missing.",
    ]),
    ("Architecture", ["__ARCH__"]),
    ("What is distributed, and how", [
        "Rank 0 (server): no data. Holds the test set, the model, the schedule.",
        "Ranks 1-5 (clients): one non-IID shard each, local SGD.",
        "",
        "Per round:",
        "  1. server picks a subset of clients",
        "  2. Comm.Split builds a communicator with only those clients",
        "  3. Bcast the global model (7 850 doubles = 63 KB)",
        "  4. each client returns (n_k * theta_k, n_k)",
        "  5. Reduce(SUM) -> weighted average -> next round",
        "",
        "A client that is not selected gets MPI.COMM_NULL and skips the round.",
    ]),
    ("Live demo", [
        "docker compose up -d --build   -> three healthy nodes",
        "make run                       -> serial baseline, timed",
        "make run-dist                  -> federated rounds on the cluster",
        "make test                      -> PASS",
        "",
        "(No demo video is recorded yet: the fallback is the same commands on any",
        "machine with MPI, with docs/FAILURE_LOG.md as the evidence from the run.)",
    ]),
    ("Correctness: the distributed answer is the same answer", [
        "We compare against a SERIAL ORACLE, not against centralized training:",
        "the same shards, the same schedule, the same seeds, the same aggregation,",
        "executed in one process.",
        "",
        "PASS requires: final models agree to 1e-6, accuracies within 0.5 pp.",
        "",
        "Measured: max |weight difference| = 1.11e-16   (float64 summation order only)",
        "",
        "Centralized vs federated accuracy is reported separately - the gap is the",
        "cost of non-IID federation, not a bug.",
    ]),
    ("Benchmarks", ["__SPEEDUP__"]),
    ("The failure: every client trained on the wrong rows", [
        "Symptom: the MPI run finished, exited 0, and printed a plausible accuracy -",
        "  but it disagreed with the oracle: 0.5530 against 0.8045, max |W diff| 0.128.",
        "",
        "Hypotheses: (1) a different schedule, (2) different per-client seeds,",
        "  (3) a different weighted average, (4) clients training on the wrong rows.",
        "Tests: schedule, seeds and aggregation were identical in both programs",
        "  (same selected clients, same shard sizes), so the first three were rejected.",
        "",
        "Root cause: the send buffer was packed in row order while Scatterv was given",
        "  shard-ordered sendcounts and displs, so every rank got a full, valid, wrong block.",
        "Fix: build the buffer in shard order, by stacking the shards in client order.",
        "Verification: oracle and MPI match round by round, max |W diff| = 1.11e-16,",
        "  and make test prints PASS. Full write-up: docs/FAILURE_LOG.md.",
    ]),
    ("Our extension + limitations", [
        "Extension: non-IID severity sweep",
        "  same data, same clients, same rounds - only classes/client changes 10 -> 2",
        "  result: not measured yet; make extension prints it, chart in docs/extension_noniid.png",
        "",
        "Limits, honestly:",
        "  - client dropout mid-round is still unhandled",
        "  - linear softmax, not a CNN (CPU-only lab machines)",
        "  - scaling is bounded by the fixed dataset size",
    ]),
    ("Who did what", [
        "Doaa Ahmed         - cluster, image, networking",
        "Bassant Mostafa    - data pipeline and the non-IID split",
        "Mohamed Ebrahim    - model, schedule and seeding",
        "Adham Abdelkader   - serial baseline and correctness",
        "Sama Mohamed       - MPI federated version",
        "Zahraa Mohamed     - benchmarks, extension and docs",
        "",
        "Everyone can explain their part and how it feeds the next one.",
    ]),
]


def wrap(text, width=95):
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out


def main():
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    for i, (title, lines) in enumerate(SLIDES, start=1):
        # header band
        c.setFillColorRGB(0.12, 0.23, 0.35)
        c.rect(0, H - 2.6 * cm, W, 2.6 * cm, stroke=0, fill=1)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(1.6 * cm, H - 1.75 * cm, title)
        c.setFont("Helvetica", 9)
        c.setFillColorRGB(0.75, 0.82, 0.9)
        c.drawRightString(W - 1.4 * cm, H - 2.15 * cm, f"SCx61 - MPI Ay7aga - {i}/10")

        y = H - 4.1 * cm
        c.setFillColorRGB(0.1, 0.1, 0.1)

        if lines and lines[0] == "__ARCH__":
            img = HERE / "architecture.png"
            if img.exists():
                c.drawImage(str(img), 1.4 * cm, 1.6 * cm, width=W - 2.8 * cm,
                            height=H - 5.4 * cm, preserveAspectRatio=True, anchor="n")
            else:
                c.setFont("Helvetica-Oblique", 13)
                c.drawString(1.6 * cm, y, "docs/architecture.png (missing)")
        elif lines and lines[0] == "__SPEEDUP__":
            # no chart on this slide: nothing has been measured yet, so the
            # table stands on its own instead of next to a placeholder image
            cols = [3.4, 10.2, 16.6, 23.0]
            head = ["Workers", "median (s)", "speedup", "efficiency"]
            top = H - 6.4 * cm
            c.setFillColorRGB(0.12, 0.23, 0.35)
            c.setFont("Helvetica-Bold", 17)
            for cx, h_ in zip(cols, head):
                c.drawString(cx * cm, top, h_)
            c.setStrokeColorRGB(0.12, 0.23, 0.35)
            c.setLineWidth(1.2)
            c.line(3.2 * cm, top - 0.5 * cm, 27.6 * cm, top - 0.5 * cm)
            c.setFillColorRGB(0.1, 0.1, 0.1)
            c.setFont("Helvetica", 16)
            yy = top - 1.9 * cm
            for w_ in ("1", "2", "4"):
                c.drawString(cols[0] * cm, yy, w_)
                for cx in cols[1:]:
                    c.drawString(cx * cm, yy, "not measured")
                yy -= 1.5 * cm
            c.setFont("Helvetica-Oblique", 13)
            c.drawString(3.4 * cm, yy - 1.0 * cm,
                         "make bench produces this table; it has not been run yet.")
        else:
            for raw in lines:
                if not raw.strip():
                    y -= 0.42 * cm
                    continue
                bullet = raw.startswith("  ")
                c.setFont("Helvetica-Bold" if raw.endswith(":") and not bullet else "Helvetica", 13)
                for ln in wrap(raw, 92):
                    c.drawString((2.4 if bullet else 1.7) * cm, y, ln)
                    y -= 0.62 * cm

        c.setFillColorRGB(0.6, 0.6, 0.6)
        c.setFont("Helvetica", 8)
        c.drawString(1.6 * cm, 0.9 * cm,
                     "SCx61 Distributed Computing - BFCAI Benha University - Fall 2026")
        c.showPage()
    c.save()
    print("wrote", OUT, f"({len(SLIDES)} slides)")


if __name__ == "__main__":
    main()
