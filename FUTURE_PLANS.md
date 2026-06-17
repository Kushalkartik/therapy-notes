# TherapyNotes API — Future Plans & Feature Roadmap

This document outlines planned future enhancements for the TherapyNotes API codebase to improve clinical utility, ensure multi-session continuity (while remaining fully compliant with zero-storage regulations), and optimize the therapist's daily workflow.

---

## 1. Executive Clinical Briefings ("Therapist Cheat Sheets")
To solve the friction where legally-compliant EMR notes (300–400 words) are too long for a therapist to read during back-to-back client sessions, we will introduce a quick-glance session summary.

* **How it works:** 
  * A button in the UI (e.g., "Generate Session Briefing") triggers an optional, on-demand fourth LLM call.
  * It takes the generated EMR note (~400 words) as input and compresses it into an ultra-compact summary (100–150 words).
* **Clinical Format:**
  * **Summary:** 1-sentence presentation.
  * **Interventions:** Key techniques practiced.
  * **Between-Session Homework:** Tasks assigned.
  * **Risk Status:** Low/Moderate/High and SI/Self-harm status.
  * **Next Session Focus:** Focus area for the next appointment.
* **Cost & Latency:** Runs in ~1.5 seconds on Gemini 2.5 Flash at negligible cost (since input tokens are small and the call is only made on-demand).

---

## 2. Multi-Session Continuity & Progression (Stateless)
Therapy is a long-term, progressive process. To track patient progress over time without violating strict data residency and zero-storage laws (MHCA 2017 & DPDPA 2023), we will implement a **stateless context-feeding pipeline**.

* **How it works:**
  * The frontend/UI will allow the therapist to optionally upload the **Previous Session Summary** (the Briefing Note) or past **ICD-11 codes**.
  * The backend receives this context in `/begin-session` alongside the new dictation and scribble image.
* **Clinical Value:**
  * **Progress Tracking:** Enables the LLM to write meaningful updates in the `progress_toward_goals` and `response_to_intervention` fields by comparing today's session to the previous session.
  * **Adaptive Formulations:** The 3P formulation and working diagnosis can adapt dynamically as symptoms resolve or shift over time.
  * **Durable Compliance:** Restores historical continuity while retaining a 100% stateless backend (zero database storage).

---

## 3. Advanced Numerical & Speech-to-Text Guardrails
To further increase the zero-edit reliability of the system:
* **Custom Vocabulary Sync:** Allow therapists to save patient-specific names, phonetic jargon, and clinical abbreviation mappings client-side, automatically appending them to Call 1 (transcription correction).
* **Failsafe Rule Engines:** Integrate regex rule checks in the python note compiler to flag clinically unrealistic inputs (e.g., homework exercise duration exceeding 90 minutes) before EMR copy compilation.
