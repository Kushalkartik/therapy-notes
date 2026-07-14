# Competition Analysis: TherapyNotes AI vs. DilSayCare

This document provides a detailed competitive analysis of **DilSayCare** (specifically their **PostSession** product) and outlines our unique positioning and strategic advantages.

---

## 1. Competitor Overview: DilSayCare (PostSession)

DilSayCare is an AI-driven clinical administration platform built specifically for Indian mental health practitioners. They operate on a dual model: a business-facing tool for therapists (`PostSession`) and a consumer-facing therapist booking marketplace.

### A. Product Features (PostSession)
* **Voice-to-Note Pipeline:** Translates audio voice notes into structured clinical notes in ~60 seconds.
* **Output Standards:** Generates Case Summaries, Mental Status Exams (MSE), ICD-11 codes with differential justifications, and Treatment Plans.
* **Format Modalities:** Supports SOAP format, along with specific therapeutic frameworks (CBT, DBT, EMDR).
* **Progress Tracking:** Maintains a persistent dashboard showing historical patient progress, risk levels, and mood trends.
* **Pricing Model:** A scalable model based on the number of sessions processed per month (sliding scale), with a 20% discount on annual billing.

---

## 2. Head-to-Head Comparison

| Feature / Metric | DilSayCare (PostSession) | TherapyNotes AI |
| :--- | :--- | :--- |
| **Primary Input** | Voice / Dictation only | **Multimodal** (Voice dictation + hand-drawn scribble pad OCR) |
| **Data Storage Model** | **Persistent Storage** (Saves patient profiles, session logs, and clinical history on their databases) | **100% Transient (Zero-Storage)** (No database. Audio and notes are purged from RAM instantly. Stored only in therapist's local browser) |
| **Legal & Privacy Compliance** | Subject to full DPDPA 2023 / HIPAA liability. Requires complex security clearances. | **Zero Legal Liability.** Cannot suffer a database breach because we do not run a database. Bypasses institutional audits. |
| **Interface Control** | Static output generation (Edit text box only) | **Interactive Co-Pilot Cards** (`✓ Accept`, `✗ Reject`, `✎ Edit` inline options for speculative clinical suggestions) |
| **Pricing Predictability** | Variable sliding scale (scales up with session volume) | Flat-rate packages (₹2,500/mo cap or ₹4,000/mo unlimited) for easy accounting |
| **Target Audience** | Individual private therapists & marketplace patients | Institutional health centers (Wellness Centers) & privacy-conscious private clinics |

---

## 3. Our Strategic Advantages (How We Win)

### Strategy 1: The "Zero-Storage" Privacy Pitch (For IIT Roorkee Wellness Center)
This is our primary weapon against DilSayCare when pitching to institutional health centers.
* **The Competitor Risk:** DilSayCare stores student therapy records, risk assessments, and mood trends on their external databases. For a university like IIT Roorkee, introducing a third-party software that holds student mental health records requires extensive legal audits, data residency compliance reviews, and carries a massive risk of PR damage if a leak occurs.
* **Our Solution:** **We store absolutely nothing.** We explain to the IIT Roorkee Wellness Center: *"Our software acts purely as a transient calculator. Student voice-notes and clinical outputs exist only in memory for 60 seconds while being compiled by the Google Vertex AI server, and are then deleted. The records reside solely on the university counselor's local device. There is zero risk of data leakage from our platform."* This cuts through weeks of legal friction and administrative red tape.

### Strategy 2: Multimodal Capabilities (Voice + Scribbles)
* **The Competitor Limit:** DilSayCare relies entirely on voice dictation.
* **Our Solution:** Most therapists naturally draw and write short bullet points on a scribble pad or tablet during a live session. Dictating everything is exhausting. By allowing them to take a photo of their handwritten notes and merge it with a short 30-second audio summary, our tool fits into a therapist's **actual workflow** much more naturally than a voice-only tool.

### Strategy 3: The "Co-Pilot" Control Interface
* **The Competitor Limit:** Giving a therapist a block of AI-generated prose creates skepticism. They have to read the whole text and manually rewrite sections if the AI makes clinical assumptions.
* **Our Solution:** We render AI-deduced clinical fields (like Affect, Insight, or CBT distortions) as highlighted **provisional cards**. The therapist can accept or edit them with a single click. This creates a psychological feeling of active collaboration (a true "Co-Pilot") rather than a black-box generator.

---

## 4. Next Action Items for Your Pilot

When you follow up with the IIT Roorkee Wellness Center counselor, use DilSayCare's presence as a validation tool:
1. **Acknowledge the Competition:** *"It is great that the Center is looking to modernize documentation. Platforms like DilSayCare show that AI-assisted documentation is the industry standard."*
2. **Hit Them with the Privacy Edge:** *"However, unlike external platforms that store student counseling records on their servers, our solution is entirely stateless. We do not run a database, which means student confidentiality is 100% protected on campus without any third-party data residency liability."*
3. **Show the Multimodal Difference:** *"We also support handwritten scribble pad merging, which fits the standard pen-and-paper counseling room workflow much better than dictation-only platforms."*
