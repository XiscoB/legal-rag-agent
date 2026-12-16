# AGE C1 Official Exam Blueprint (INAP — Spain)

Reference blueprint documenting the official structure, historical block weights, scoring rules,
and *Supuesto Práctico* (case study) format of the Spanish **Cuerpo General Administrativo de la
Administración del Estado (Subgrupo C1 — Ingreso Libre)** competitive exam administered by the
**INAP** (*Instituto Nacional de Administración Pública*).

This document is the source of truth for the weighting profiles, scoring formulas, and case-study
generation prompts used in `boe-study-agent` (Spec `003`).

---

## 1. Official Exercise Structure (Single 100-Minute Session)

Both parts are taken together in a single **100-minute** session, with **4 options (`A`/`B`/`C`/`D`)**
per question (single correct answer) and identical penalty rules:

- **Correct answer**: `+1.0` raw point
- **Wrong answer**: `-1/3` raw point (`-0.3333`)
- **Blank / skipped**: `0.0` raw points (no penalty)
- **Eliminatory scoring**: Each part is scaled **0 to 50 points**, requiring a minimum of **25.00
  points** (plus any competitive cutoff set by the tribunal) in **both** parts independently.

---

## 2. Part 1 — General Multiple-Choice Questionnaire (`age_c1_parte1`)

- **Total**: **70 ordinary questions** + 5 reserve questions.
- **Official split fixed by INAP rules**:
  - **40 questions (57.14%)** across **Blocks I–V** (Legal & Administrative syllabus, 37 topics).
  - **30 questions (42.86%)** exclusively on **Block VI** (Basic IT, Windows 11, Microsoft 365,
    ENS, ENI, EU AI Act).
- **Historical distribution within Blocks I–V** (INAP does not publish fixed sub-quotas for B1–B5;
  ranges below reflect recent 2023–2025 official exams and syllabus density):

| Block | Official Syllabus Area | Historical Range (of 70) | Default Midpoint Weight | Expected Count in 70-Q Exam |
| :--- | :--- | :---: | :---: | :---: |
| **B1** | Organización del Estado y de la Administración Pública (11 topics) | 7–10 | **12.14%** (`0.1214`) | ~8.5 |
| **B2** | Organización de Oficinas Públicas, Electrónica y LOPDGDD (4 topics) | 4–6 | **7.14%** (`0.0714`) | ~5.0 |
| **B3** | Derecho Administrativo General — LPACAP, LRJSP, LCSP, Políticas Sociales (7 topics) | 8–11 | **14.29%** (`0.1429`) | ~10.0 |
| **B4** | Gestión de Personal — TREBEP, RD 364/1995, Laboral y Seg. Social (9 topics) | 8–10 | **13.57%** (`0.1357`) | ~9.5 |
| **B5** | Gestión Financiera — LGP, Subvenciones, Dietas, ACF, Pagos a Justificar (6 topics) | 6–8 | **10.00%** (`0.1000`) | ~7.0 |
| **B6** | Informática Básica y Ofimática — Windows 11, Office 365, ENS/ENI/IA (8 topics) | **30 (fixed)** | **42.86%** (`0.4286`) | **30.0** |
| **Total** | **All 6 Blocks (45 topics)** | **70** | **100.00%** | **70.0** |

> **Renormalization Rule**: When the local PostgreSQL corpus only has a subset of blocks indexed
> (for example, only `B3` or `B1 + B3`), `boe-study-agent` renormalizes the active profile weights
> over the available blocks so exam generation never fails on partial corpora.

---

## 3. Part 2 — Practical Case Study (`age_c1_parte2` / `supuesto_practico`)

- **Total**: Candidate chooses **1 of 2 practical cases**; **20 ordinary questions** + 5 reserve
  questions linked directly to the chosen case narrative.
- **Eligible blocks**: Strictly **Blocks II, III, IV, and V** (`B1` and `B6` are excluded).
- **Default realistic block distribution** (`age_c1_parte2`):

| Block | Practical Case Focus Areas | Default Weight | Expected Count in 20-Q Case |
| :--- | :--- | :---: | :---: |
| **B3** | Procedimiento Administrativo (Ley 39/2015, Ley 40/2015) & Contratación (LCSP) | **35.0%** (`0.35`) | 7 |
| **B4** | Gestión de Personal (TREBEP, RD 364/1995: situaciones, provisión, permisos, disciplinario) | **30.0%** (`0.30`) | 6 |
| **B5** | Gestión Financiera (LGP fases A-D-O-K-P, modificaciones de crédito, plurianuales, ACF, LGS) | **25.0%** (`0.25`) | 5 |
| **B2** | Oficinas Públicas, Registro Electrónico, Protección de Datos (LOPDGDD), Atención al Ciudadano | **10.0%** (`0.10`) | 2 |
| **Total** | **Blocks II–V Only** | **100.0%** | **20** |

### Anatomy of an Authentic INAP *Supuesto Práctico*

1. **Administrative Setting**: A realistic Spanish ministerial unit (e.g., *Subdirección General de
   Gestión Económica y Recursos Humanos de un Ministerio* or an *Organismo Autónomo*).
2. **Interwoven Realistic Facts**: Named neutral civil servants (career officials C1/A2, interim
   staff), citizens, and bidding companies with concrete dates, monetary amounts (excluding VAT),
   requests, appeals, leave petitions, minor contracts, and budget shortfalls.
3. **Chained Applied Questions**: Each question references the concrete facts, dates, or characters
   from the case narrative while testing exact statutory rules (deadlines in business days vs
   months, silence effects, competent approving organs, minor contract thresholds, credit
   modification limits, leave job-reservation periods).

### Reference Case Archetypes (Synthetic Style Anchors)

#### Archetype A — Ministerial Administrative Unit (B3 + B4 + B5 + B2)
- *Scenario*: A Subdirección General processes (1) a citizen's incomplete electronic application
  requiring a 10-day amendment (*subsanación*, Ley 39/2015 art. 68) and later an express refusal
  appealed via *recurso de alzada* (art. 122), (2) a minor supply contract for €13,500 excl. VAT
  (LCSP art. 118), (3) a C1 career official requesting *excedencia por cuidado de familiares*
  (TREBEP art. 89.4), and (4) an urgent office expense paid via *Anticipo de Caja Fija* (RD
  725/1989) plus a credit transfer between Chapter 2 and Chapter 6 (LGP art. 52).

#### Archetype B — Autonomous Body Grants, Staff & Electronic Records (B3 + B4 + B5 + B2)
- *Scenario*: An Autonomous Body (*Organismo Autónomo*) manages (1) a competitive grant call with
  6-month resolution deadline and negative silence (LGS art. 25), (2) a disciplinary proceeding and
  provisional suspension of a civil servant (TREBEP arts. 95–98), (3) an *encomienda de gestión*
  and administrative agreement with 4-year max duration + 4-year extension (Ley 40/2015 arts. 11 &
  49), and (4) a citizen's GDPR access/erasure request on an electronic file (LOPDGDD / Ley
  39/2015 art. 13).

---

## 4. Weighted Readiness Index (Progress Analytics)

To reflect true exam impact rather than raw average across unequally weighted blocks,
`boe-study-agent` computes a **Weighted AGE C1 Readiness Score** (`weighted_readiness_pct`) using
the active `age_c1_parte1` weights renormalized over blocks with recorded attempts, alongside raw
per-block and per-law accuracy.
