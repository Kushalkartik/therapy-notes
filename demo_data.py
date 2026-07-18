# demo_data.py

DEMO_DATASETS = {
    # ==================== INTAKE DEMOS ====================
    "demo_intake_1.wav": {
        "request_id": "DEMO_INTAKE_1",
        "english_transcript": (
            "Client is a 19-year-old first-year student at IIT Roorkee who presents with significant academic pressure "
            "and anxiety that began approximately three months ago, coinciding with the start of their second semester. "
            "The acute trigger was receiving a poor grade on their first internal assessment, which severely challenged "
            "their lifelong self-concept of academic excellence. Symptoms progressed from initial worry and sleep "
            "initiation issues into concentration difficulties and avoidance of lectures, leading to social withdrawal "
            "in their hostel. Client sought help after missing two major assignment deadlines last week, prompted "
            "by a classmate who noticed their distress."
        ),
        "scribble_context": (
            "Intake scribble: 19yo male university student at IITR. Onset: 3mo ago. Anxious mood, slouched posture, coherent thought. "
            "SI/SH: Absent. Form: Academic perfectionism. Plan: CBT psychoeducation, 25min physical activity daily."
        ),
        "corrections_made": ["Corrected 'CBT' phonetic alignment", "Normalized 'IIT Roorkee' spelling"],
        "duration_seconds": 42.0,
        "complete": False,
        "history_questions": [
            "Has the client attended therapy or taken psychiatric medication in the past?",
            "Are there any physical health conditions or relevant medical history?",
            "Is there any family history of mental health or psychiatric conditions?",
            "Could you share any details about their relationships, peer dynamics, or upbringing?",
            "Did the client report any alcohol, tobacco, or substance use?"
        ],
        "mse_questions": [
            "Was the client's thinking logical and oriented, and did they exhibit fair insight?",
            "Were there any signs of unusual sensory experiences or hallucinations?"
        ],
        "missing_elements": [
            "Psychiatric History",
            "Medical History",
            "Family History",
            "Social & Developmental History",
            "Substance Use History"
        ],
        "completeness_score": 65
    },
    "demo_intake_2.wav": {
        "request_id": "DEMO_INTAKE_2",
        "english_transcript": (
            "Client is Priya, a 23-year-old postgraduate HSS student presenting with pervasive worry, muscle tension, "
            "and somatic anxiety symptoms. She describes constant apprehension about her thesis, future job prospects, "
            "and peer relationships, which she has struggled with for over six months. She appeared restless, frequently "
            "shifting in her chair. Speech was rapid but clear. Subjective mood is anxious and overwhelmed. Thought "
            "content revolves around chronic catastrophizing about future outcomes. Denies SI/SH or intent to harm others."
        ),
        "scribble_context": (
            "Scribble: 23yo female Priya, postgraduate. Somatic anxiety, chronic worry, restless. SI/SH: Denied. "
            "Family history: Not reported."
        ),
        "corrections_made": ["Corrected 'Priya' spelling", "Normalized 'HSS' abbreviation"],
        "duration_seconds": 45.5,
        "complete": False,
        "history_questions": [
            "Has Priya ever sought previous counseling or psychiatric medication?",
            "Are there any relevant medical history or current physical conditions?",
            "Is there a family history of anxiety, depression, or other conditions?",
            "Tell me more about her upbringing in Mumbai, social life, and peers.",
            "Does Priya use any substances like alcohol, nicotine, or others?"
        ],
        "mse_questions": [
            "Did you observe any psychomotor behaviors, and was her orientation intact?",
            "Describe her subjective mood vs. objective affect and her level of insight."
        ],
        "missing_elements": [
            "Psychiatric History",
            "Medical History",
            "Family History",
            "Social & Developmental History",
            "Substance Use History"
        ],
        "completeness_score": 63
    },
    "demo_intake_3.wav": {
        "request_id": "DEMO_INTAKE_3",
        "english_transcript": (
            "Client Rohit, a 26-year-old software engineer presenting with persistent low mood, loss of interest in his "
            "usual hobbies, and severe fatigue lasting 5 weeks. He describes significant work burnout and feeling disconnected "
            "from his friends and family. He has low energy, flat affect, and slowed speech. He denies active suicidal "
            "plan but reports passive feelings of worthlessness. He wants to work on re-engaging with daily activities."
        ),
        "scribble_context": (
            "Scribble: 26yo male Rohit SE. Low mood, anhedonia 5wks, fatigue. SI: Passive worthlessness. "
            "Modality: Behavioral activation."
        ),
        "corrections_made": ["Corrected 'Rohit' spelling", "Normalized 'anhedonia' spelling"],
        "duration_seconds": 48.0,
        "complete": False,
        "history_questions": [
            "Has Rohit had any past psychiatric diagnoses or therapy?",
            "Are there any medical conditions or chronic diseases reported?",
            "Is there any family history of depressive disorders or suicide?",
            "Describe Rohit's childhood in Bangalore, current work relationships, and social support.",
            "Does Rohit drink alcohol, smoke, or use other substances?"
        ],
        "mse_questions": [
            "Describe Rohit's appearance, grooming, and psychomotor presentation.",
            "Describe his mood, affect congruence, and cognitive orientation during the session."
        ],
        "missing_elements": [
            "Psychiatric History",
            "Medical History",
            "Family History",
            "Social & Developmental History",
            "Substance Use History"
        ],
        "completeness_score": 64
    },
    "demo_intake_4.wav": {
        "request_id": "DEMO_INTAKE_4",
        "english_transcript": (
            "Client Ananya is a 19-year-old first-year architecture student presenting with intense anxiety in social "
            "situations, particularly public presentations and classroom discussions. She reports avoiding campus social "
            "events and sitting at the back of classes. Posture was closed, avoiding direct eye contact. Speech was soft "
            "and hesitant. Mood is highly self-critical and anxious. Thought process is organized but dominated by fears "
            "of negative evaluation by peers. Denies any SI/SH."
        ),
        "scribble_context": (
            "Scribble: 19yo female Ananya, architecture student. Social phobia, fears negative evaluation. "
            "Speech soft, closed posture. SI/SH: Denied."
        ),
        "corrections_made": ["Corrected 'Ananya' spelling", "Normalized 'graded exposure' spelling"],
        "duration_seconds": 40.5,
        "complete": False,
        "history_questions": [
            "Has Ananya had prior counseling or medication for social anxiety?",
            "Are there any physical medical history or current conditions?",
            "Is there any history of social anxiety or phobias in her family?",
            "Describe her social environment at IIT Roorkee, friendships, and developmental history.",
            "Does Ananya consume alcohol or use other substances?"
        ],
        "mse_questions": [
            "Describe her speech characteristics, posture, and non-verbal behaviors.",
            "Describe her insight, thought process, and if there are any perceptual disturbances."
        ],
        "missing_elements": [
            "Psychiatric History",
            "Medical History",
            "Family History",
            "Social & Developmental History",
            "Substance Use History"
        ],
        "completeness_score": 65
    },
    "demo_intake_5.wav": {
        "request_id": "DEMO_INTAKE_5",
        "english_transcript": (
            "Client Dev is a 28-year-old PhD research scholar presenting with recurrent, unexpected panic attacks "
            "characterized by chest tightness, rapid heart rate, and fear of losing control. The attacks started 2 months "
            "ago. He has developed significant anticipatory anxiety about having another attack in the lab. He appears "
            "hypervigilant, scanning the room. Speech is normal. Mood is anxious. Thought content is preoccupied with "
            "physical health concerns. Denies SI/SH."
        ),
        "scribble_context": (
            "Scribble: 28yo PhD scholar. Panic attacks, hypervigilant, chest tightness. SI/SH: Absent. "
            "Caffeine: High intake. Focus: PMR."
        ),
        "corrections_made": ["Corrected 'Dev' spelling", "Normalized 'PhD' abbreviation"],
        "duration_seconds": 43.5,
        "complete": False,
        "history_questions": [
            "Has Dev had prior psychiatric treatment or diagnoses?",
            "Are there any cardiovascular or physical health history?",
            "Is there a family history of panic or other psychiatric conditions?",
            "Tell me more about his childhood, academic stressors in PhD, and relationships.",
            "Does Dev consume caffeine, alcohol, or other substances?"
        ],
        "mse_questions": [
            "Describe Dev's behavior, psychomotor state, and speech characteristics.",
            "Describe his thought content, orientation, and level of insight regarding panic."
        ],
        "missing_elements": [
            "Psychiatric History",
            "Medical History",
            "Family History",
            "Social & Developmental History",
            "Substance Use History"
        ],
        "completeness_score": 62
    },

    # ==================== PROGRESS DEMOS ====================
    "demo_progress_1.wav": {
        "request_id": "DEMO_PROGRESS_1",
        "english_transcript": (
            "Client Kushal is a 19-year-old engineering student attending his first follow-up session. He reports partial progress "
            "in establishing a daily routine and attempting physical activity. However, sleep latency remains high due "
            "to persistent worry about upcoming evaluations. We reviewed his homework of recording automatic perfectionistic "
            "thoughts and introduced basic cognitive restructuring techniques."
        ),
        "scribble_context": "Scribble notes: 19yo male Kushal. Exam anxiety, sleep hygiene homework, PMR review, perfectionist thoughts.",
        "corrections_made": ["Corrected 'Kushal' spelling", "Normalized 'PMR' abbreviation"],
        "duration_seconds": 28.5,
        "complete": False,
        "history_questions": [],
        "mse_questions": [
            "Observations on client's appearance, grooming, or presentation?",
            "How did the client respond during the session?",
            "Progress or regression observed since last month?",
            "Therapist's brief clinical formulation or drivers of distress?",
            "Next session focus, referrals, or plan updates?"
        ],
        "missing_elements": ["MSE Speech/Psychomotor", "Detailed Sleep Analysis"],
        "completeness_score": 75
    },
    "demo_progress_2.wav": {
        "request_id": "DEMO_PROGRESS_2",
        "english_transcript": (
            "Client Priya is a 23-year-old HSS student here for follow-up. She reports practicing Progressive Muscle "
            "Relaxation (PMR) twice this week, which slightly reduced her shoulder tension. Worry about her thesis remains "
            "high but she is utilizing worry-time strategies to limit ruminations. Affect was slightly brighter today, "
            "speech normal. Denies SI/SH."
        ),
        "scribble_context": "Scribble: 23yo female Priya. GAD progress, PMR practice, worry-time HW.",
        "corrections_made": ["Corrected 'Priya' spelling", "Normalized 'PMR' spelling"],
        "duration_seconds": 30.0,
        "complete": False,
        "history_questions": [],
        "mse_questions": [
            "Observations on client's appearance, grooming, or presentation?",
            "How did the client respond during the session?",
            "Progress or regression observed since last month?",
            "Therapist's brief clinical formulation or drivers of distress?",
            "Next session focus, referrals, or plan updates?"
        ],
        "missing_elements": ["MSE Speech/Psychomotor", "Detailed Worry Ruminations"],
        "completeness_score": 76
    },
    "demo_progress_3.wav": {
        "request_id": "DEMO_PROGRESS_3",
        "english_transcript": (
            "Client Rohit is a 26-year-old engineer attending a follow-up session for depression. He reports completing "
            "his homework of taking a 15-minute walk daily and messaging one friend. He notes a slight improvement in "
            "baseline energy levels and feels less isolated, though feelings of worthlessness are still present in the "
            "evenings. Subjective mood is slightly improved. Affect is congruent. Denies SI/SH."
        ),
        "scribble_context": "Scribble: 26yo male Rohit. Depression progress, walks homework, social contact.",
        "corrections_made": ["Corrected 'Rohit' spelling", "Normalized 'depression' spelling"],
        "duration_seconds": 32.5,
        "complete": False,
        "history_questions": [],
        "mse_questions": [
            "Observations on client's appearance, grooming, or presentation?",
            "How did the client respond during the session?",
            "Progress or regression observed since last month?",
            "Therapist's brief clinical formulation or drivers of distress?",
            "Next session focus, referrals, or plan updates?"
        ],
        "missing_elements": ["MSE Speech/Psychomotor", "Detailed Social Contact Analysis"],
        "completeness_score": 75
    },
    "demo_progress_4.wav": {
        "request_id": "DEMO_PROGRESS_4",
        "english_transcript": (
            "Client Ananya is a 19-year-old architecture student here for follow-up. She successfully completed her graded "
            "exposure task of asking one question during a studio tutorial. She reported high anxiety during the task but "
            "recognized that her predicted catastrophic outcome (being laughed at) did not occur. We co-created the next "
            "exposure level."
        ),
        "scribble_context": "Scribble: 19yo female Ananya. Social anxiety progress, graded exposure completed, next exposure plan.",
        "corrections_made": ["Corrected 'Ananya' spelling", "Normalized 'graded exposure' spelling"],
        "duration_seconds": 29.5,
        "complete": False,
        "history_questions": [],
        "mse_questions": [
            "Observations on client's appearance, grooming, or presentation?",
            "How did the client respond during the session?",
            "Progress or regression observed since last month?",
            "Therapist's brief clinical formulation or drivers of distress?",
            "Next session focus, referrals, or plan updates?"
        ],
        "missing_elements": ["MSE Speech/Psychomotor", "Detailed Graded Exposure Analysis"],
        "completeness_score": 77
    },
    "demo_progress_5.wav": {
        "request_id": "DEMO_PROGRESS_5",
        "english_transcript": (
            "Client Dev is a 28-year-old PhD scholar here for follow-up. He reports having one panic attack this week but "
            "successfully utilized slow diaphragmatic breathing to manage it without fleeing the room. Today we practiced "
            "hyperventilation as an interoceptive exposure exercise in session to desensitize him to physical symptoms."
        ),
        "scribble_context": "Scribble: 28yo PhD scholar. Panic progress, diaphragmatic breathing used, interoceptive exposure in session.",
        "corrections_made": ["Corrected 'Dev' spelling", "Normalized 'diaphragmatic breathing' spelling"],
        "duration_seconds": 31.0,
        "complete": False,
        "history_questions": [],
        "mse_questions": [
            "Observations on client's appearance, grooming, or presentation?",
            "How did the client respond during the session?",
            "Progress or regression observed since last month?",
            "Therapist's brief clinical formulation or drivers of distress?",
            "Next session focus, referrals, or plan updates?"
        ],
        "missing_elements": ["MSE Speech/Psychomotor", "Detailed Panic Attack Analysis"],
        "completeness_score": 74
    }
}
