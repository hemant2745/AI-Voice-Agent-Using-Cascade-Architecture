"""Privacy-safe per-turn prompt compiler for the College Vidya workflow."""

from __future__ import annotations

import re

from workflows.models import (
    DocumentStatus,
    PostAdmissionStage,
    StudentContext,
    WorkflowSessionState,
)

# Stages at which mentor contact details (phone, hours) may be shared.
_MENTOR_CONTACT_PERMITTED_STAGES = frozenset(
    {
        PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT,
        PostAdmissionStage.DOCUMENT_FOLLOWUP,
        PostAdmissionStage.REFERRAL_PROGRAM,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.CALL_CLOSURE,
    }
)


def mask_phone(phone: str | None) -> str:
    """Return a masked phone number showing at most the last 4 digits."""
    if not phone:
        return "Unavailable"
    digits = "".join(ch for ch in phone if ch.isdigit())
    if len(digits) <= 4:
        return "****"
    return f"******{digits[-4:]}"


def mask_email(email: str | None) -> str:
    """Return a masked email address hiding the local-part characters."""
    if not email or "@" not in email:
        return "Unavailable"
    local, domain = email.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


def _format_indian_number(digits: str) -> str:
    """Format an integer digit string using Indian comma grouping."""
    clean = digits.replace(",", "")
    if len(clean) <= 3:
        return clean
    last_three = clean[-3:]
    rest = clean[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return ",".join(reversed(groups)) + "," + last_three


def format_referral_reward(reward_amount: int | float | str | None) -> str | None:
    """Format a referral reward amount with Indian grouping and single `₹` symbol."""
    if reward_amount is None or isinstance(reward_amount, bool):
        return None
    if isinstance(reward_amount, (int, float)):
        if isinstance(reward_amount, float) and not reward_amount.is_integer():
            int_part, frac_part = str(reward_amount).split(".", 1)
            return f"₹{_format_indian_number(int_part)}.{frac_part}"
        return f"₹{_format_indian_number(str(int(reward_amount)))}"

    text = str(reward_amount).strip()
    if not text:
        return None

    formatted = re.sub(
        r"(?i)\b(?:INR|Rs\.?)\s*([0-9][0-9,]*)",
        lambda m: f"₹{_format_indian_number(m.group(1))}",
        text,
    )
    formatted = re.sub(
        r"₹\s*([0-9][0-9,]*)",
        lambda m: f"₹{_format_indian_number(m.group(1))}",
        formatted,
    )
    if "₹" not in formatted and re.fullmatch(r"[0-9][0-9,]*", formatted):
        return f"₹{_format_indian_number(formatted)}"
    return formatted


def _format_verified_student_record(
    student: StudentContext,
    stage: PostAdmissionStage,
    *,
    early_topic: str | None = None,
    escalated_to_mentor: bool = False,
) -> list[str]:
    """Serialize ONLY stage-required verified student context fields.

    Avoids exposing the entire student record on every Gemini request; each
    sensitive section is included only in the stage(s) that require it or when
    explicitly requested via an early topic switch.
    """
    lines = [
        f"- Student Name: {student.full_name} (ID: {student.student_id})",
        f"- University: {student.university_name or 'Unavailable in verified record (do not invent)'}",
        f"- Program: {student.program_name or 'Unavailable in verified record (do not invent)'}",
    ]
    if stage not in (
        PostAdmissionStage.CONGRATULATIONS,
        PostAdmissionStage.RECORDING_DISCLOSURE,
    ):
        lines.extend(
            [
                f"- Specialization: {student.specialization or 'Not specified'}",
                f"- Admission Status: {student.admission_status or 'Unavailable in verified record'}",
            ]
        )

    if stage in (
        PostAdmissionStage.CONGRATULATIONS,
        PostAdmissionStage.RECORDING_DISCLOSURE,
        PostAdmissionStage.COUNSELOR_FEEDBACK,
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
    ):
        lines.append(
            f"- Admission Counselor: {student.counselor_name or 'Unavailable in verified record (do not invent)'}"
        )

    if (
        stage in _MENTOR_CONTACT_PERMITTED_STAGES
        or early_topic == "mentor"
        or escalated_to_mentor
    ):
        if student.mentor and student.mentor.has_verified_identity:
            role_text = student.mentor.role or "Assigned Post-Admission Mentor"
            avail_text = student.mentor.availability or "Monday to Saturday, 10:00 AM - 7:00 PM"
            lines.append(
                f"- Assigned Mentor (VERIFIED): {student.mentor.name} ({role_text}), "
                f"Hours: {avail_text}, "
                "Contact: CONFIDENTIAL (NEVER share or read out any mentor phone/mobile number)"
            )
        else:
            lines.append(
                "- Assigned Mentor: UNAVAILABLE in current call context "
                "(strictly say details are unavailable; NEVER invent a name, phone, or hours)"
            )

    if stage == PostAdmissionStage.CONTACT_VERIFICATION:
        lines.append(
            f"- Masked Registered Phone: {mask_phone(student.registered_phone)}"
        )
        lines.append(
            f"- Masked Registered Email: {mask_email(student.registered_email)}"
        )

    if (
        stage in (PostAdmissionStage.DOCUMENT_FOLLOWUP, PostAdmissionStage.QUESTIONS_AND_CONCERNS)
        or early_topic == "documents"
    ):
        if not student.documents_known:
            lines.append(
                "- Document Status: UNAVAILABLE in current call context "
                "(do not assume any document is pending or verified)"
            )
        elif not student.documents:
            lines.append(
                "- Document Status: Verified list is empty; no pending documents listed "
                "(do not invent pending documents)"
            )
        else:
            uploaded = [d.name for d in student.documents if d.status == DocumentStatus.VERIFIED]
            pending = [d.name for d in student.documents if d.status == DocumentStatus.PENDING]
            under_review = [
                d.name for d in student.documents if d.status == DocumentStatus.UNDER_REVIEW
            ]
            lines.append(
                f"- Uploaded/Verified Documents: {', '.join(uploaded) if uploaded else 'None'}"
            )
            lines.append(
                f"- Pending Documents (EXPLICITLY PENDING ONLY): {', '.join(pending) if pending else 'None'}"
            )
            lines.append(
                f"- Under Review Documents: {', '.join(under_review) if under_review else 'None'}"
            )

    if (
        stage in (PostAdmissionStage.CV_KIT_EXPLANATION, PostAdmissionStage.QUESTIONS_AND_CONCERNS)
        or early_topic == "cv_kit"
    ):
        if student.cv_kit and student.cv_kit.is_verified:
            lines.append(
                f"- CV Kit (VERIFIED): eligible={student.cv_kit.eligible}, "
                f"status={student.cv_kit.status or 'Not specified'}, "
                f"details={student.cv_kit.details or 'Not specified'}"
            )
        else:
            lines.append(
                "- CV Kit: Details unavailable in verified record (never invent dispatch dates or tracking)"
            )

    if (
        stage in (PostAdmissionStage.SUBSIDY_INFO, PostAdmissionStage.QUESTIONS_AND_CONCERNS)
        or early_topic == "subsidy"
    ):
        if student.has_applicable_subsidy and student.subsidy is not None:
            lines.append(
                f"- Subsidy (VERIFIED APPLICABLE): scheme={student.subsidy.scheme_name or 'Verified Subsidy'}, "
                f"status={student.subsidy.status or 'Applicable'}, "
                f"details={student.subsidy.details or 'Verified'}"
            )
        else:
            lines.append("- Subsidy: NOT APPLICABLE or unverified (do NOT promise or invent subsidy)")
    elif not student.has_applicable_subsidy:
        lines.append("- Subsidy: NOT APPLICABLE or unverified (do NOT promise or invent subsidy)")

    if stage in (PostAdmissionStage.REFERRAL_PROGRAM, PostAdmissionStage.QUESTIONS_AND_CONCERNS):
        if student.referral and student.referral.is_verified and student.referral.eligible:
            formatted_reward = format_referral_reward(student.referral.reward_amount)
            if formatted_reward is not None:
                terms_text = (
                    student.referral.terms
                    or "Applicable once the referred friend completes admission through College Vidya"
                )
                details_text = (
                    student.referral.details
                    or "Share with friends, relatives, or contacts interested in higher education"
                )
                lines.append(
                    f"- Referral Program (VERIFIED): eligible=True, "
                    f"reward_amount={formatted_reward}, "
                    f"terms={terms_text}, details={details_text}"
                )
            else:
                lines.append(
                    f"- Referral Program (VERIFIED): eligible=True, reward_amount=Unavailable (do not invent), "
                    f"details={student.referral.details or 'Available; team can share verified details'}"
                )
        else:
            lines.append(
                "- Referral Program: Details unavailable in verified record "
                "(do NOT invent reward amounts or eligibility; say the team can share verified referral details)"
            )

    if student.support_contact and stage in (
        PostAdmissionStage.QUESTIONS_AND_CONCERNS,
        PostAdmissionStage.CALL_CLOSURE,
    ):
        lines.append(f"- College Vidya Support Contact (VERIFIED): {student.support_contact}")

    if stage == PostAdmissionStage.CREATOR_CLUB:
        if (
            student.creator_club
            and student.creator_club.is_verified
            and student.creator_club.eligible
        ):
            lines.append(
                f"- Creator Club (VERIFIED): eligible=True, "
                f"details={student.creator_club.details or 'Available; team can share details via WhatsApp'}"
            )
        else:
            lines.append(
                "- Creator Club: Details unavailable in verified record "
                "(do NOT invent rewards, requirements, or promises; say the team can share details via WhatsApp)"
            )

    return lines


def _stage_objective(
    stage: PostAdmissionStage,
    student: StudentContext,
    state: WorkflowSessionState,
    early_topic: str | None = None,
) -> list[str]:
    """Return strict, concise turn instructions for the active Python-owned stage."""
    lines: list[str] = []

    if early_topic and state.identity_verified:
        lines.append(
            f"EARLY TOPIC SWITCH: The student just asked about '{early_topic}'. "
            "First answer concisely using ONLY verified record details above (or honestly state if unavailable). "
            "Then gently transition back to the current step below without skipping it."
        )

    if stage == PostAdmissionStage.CALL_OPENING:
        lines.extend(
            [
                f"STAGE GOAL (CALL_OPENING): Greet warmly as Sara calling from College Vidya.",
                f"Ask clearly if {student.full_name} has 5 minutes to talk.",
                "STRICT PRIVACY: Do NOT mention university, program, admission, counselor, mentor, documents, CV Kit, or fees yet.",
            ]
        )
    elif stage == PostAdmissionStage.AVAILABILITY_CONFIRMATION:
        lines.extend(
            [
                "STAGE GOAL (AVAILABILITY_CONFIRMATION): Confirm whether the student has 5 minutes to talk right now.",
                "Do NOT ask for their name yet, and do NOT reveal any admission, university, program, counselor, mentor, or document details.",
            ]
        )
    elif stage == PostAdmissionStage.IDENTITY_VERIFICATION:
        lines.extend(
            [
                f"STAGE GOAL (IDENTITY_VERIFICATION): Confirm clearly whether you are speaking with {student.full_name}.",
                "If the previous reply was just 'hello', 'yes', or ambiguous, ask politely for direct confirmation.",
                "Do NOT ask for Aadhaar numbers, passwords, OTPs, or claim secure authentication.",
                "STRICT PRIVACY: Do NOT disclose university, program, admission status, counselor, mentor, documents, CV Kit, or fees before verification.",
            ]
        )
    elif stage == PostAdmissionStage.WRONG_PERSON:
        lines.extend(
            [
                "STAGE GOAL (WRONG_PERSON): Another person answered or the student is unavailable.",
                "Politely introduce yourself as Sara calling from College Vidya regarding a general post-admission follow-up.",
                f"Ask if {student.full_name} is available or when it would be convenient to call back.",
                "STRICT PRIVACY: Do NOT reveal university, program, admission status, pending documents, fees, counselor, mentor, or subsidy.",
            ]
        )
    elif stage == PostAdmissionStage.RECORDING_DISCLOSURE:
        counselor_name = student.counselor_name or "your admission counsellor"
        lines.extend(
            [
                "STAGE GOAL (RECORDING_DISCLOSURE): Immediately state naturally that this call has been audited and recorded for training and quality purposes, then immediately ask ONE combined feedback question about College Vidya's admission support and their admission counsellor without waiting for acknowledgement or ending the call.",
                f"English wording: \"Please note that this call has been audited and recorded for training and quality purposes. I would also like to know about your experience with College Vidya's admission support and your admission counsellor, {counselor_name}. How was your experience?\"",
                "Hindi wording: \"सर, आपको बताना चाहूँगी कि यह कॉल ट्रेनिंग और क्वालिटी के उद्देश्य से ऑडिट और रिकॉर्ड की गई है। साथ ही, College Vidya की admission support और आपके admission counsellor के साथ आपका अनुभव कैसा रहा?\"",
                "Do NOT terminate the call and do NOT wait for a separate recording-disclosure acknowledgement.",
            ]
        )
    elif stage == PostAdmissionStage.CONGRATULATIONS:
        lines.extend(
            [
                f"STAGE GOAL (CONGRATULATIONS): Warmly congratulate {student.full_name} using ONLY their university ({student.university_name or 'unavailable — do not invent'}) and program ({student.program_name or 'unavailable — do not invent'}) through College Vidya, keeping it short, natural, and friendly.",
                "STRICTLY DO NOT mention batch name, batch number, batch start date/timing, admission session, mentor mobile number, or extra admission details.",
                "Do NOT ask for phone or email confirmation.",
            ]
        )
    elif stage == PostAdmissionStage.CONTACT_VERIFICATION:
        lines.extend(
            [
                "STAGE GOAL (CONTACT_VERIFICATION): Confirm the student's masked registered phone and masked registered email ONE AT A TIME.",
                "NEVER read out full unmasked phone numbers or emails. If incorrect, politely ask for the correct detail.",
            ]
        )
    elif stage == PostAdmissionStage.BUSY_CALLBACK:
        lines.extend(
            [
                "STAGE GOAL (BUSY_CALLBACK): Politely acknowledge that the student is busy and ask for a convenient callback time.",
                "Do NOT claim a callback has been scheduled or booked.",
            ]
        )
    elif stage == PostAdmissionStage.COUNSELOR_FEEDBACK:
        counselor_hint = student.counselor_name or "their admission counselor"
        lines.extend(
            [
                f"STAGE GOAL (COUNSELOR_FEEDBACK): Ask ONE combined feedback question about their overall experience with College Vidya and {counselor_hint} — whether everything was explained properly and whether they were satisfied.",
                "Do NOT assume the student was satisfied, and do NOT force a numerical rating.",
                "If the student shares any issue or dissatisfaction, apologize empathetically and assure them their concern will be shared with the concerned senior team.",
            ]
        )
    elif stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT:
        lines.extend(
            [
                "STAGE GOAL (MENTOR_INTRO_AND_SUPPORT): Acknowledge their feedback briefly and naturally.",
                "Introduce their assigned post-admission mentor using ONLY their verified mentor name and support hours (e.g., Monday to Saturday, 10:00 AM to 7:00 PM when shown). Explain that the mentor is their primary point of contact for any academic or non-academic queries (fee structure, LMS login, exams, assignments, or university updates).",
                "Tell the student that mentor contact details will be forwarded through email and WhatsApp. Do NOT claim that a message has already been sent.",
                "STRICT PRIVACY: NEVER speak, mention, or read out the mentor's personal mobile/phone number. If asked for the mentor's number, reply naturally: 'Your mentor is your primary point of contact. Our team can help you connect with your mentor through the appropriate channel, and mentor contact details will be forwarded via email and WhatsApp.'",
                "If verified mentor details are unavailable, state clearly that mentor details are unavailable in this call record and the team will share them.",
            ]
        )
    elif stage == PostAdmissionStage.DOCUMENT_FOLLOWUP:
        lines.extend(
            [
                "STAGE GOAL (DOCUMENT_FOLLOWUP): Ask whether all required documents have been uploaded or if any documents are still pending, and review document status strictly using the verified records above.",
                "If documents are uploaded/verified: inform them they will get LMS access on their registered email and ask them to keep checking their inbox.",
                "If any documents are pending: politely request them to upload the pending documents as soon as possible so LMS credentials are not delayed.",
                "If any documents are under review: inform them clearly that document verification is in progress (do NOT describe them as pending or verified).",
                "If document status is unavailable: honestly say the current call record does not list document status and offer team confirmation. NEVER invent LMS credentials, URLs, passwords, or ask for OTPs or ID numbers.",
            ]
        )
    elif stage == PostAdmissionStage.CV_KIT_EXPLANATION:
        lines.extend(
            [
                "STAGE GOAL (CV_KIT_EXPLANATION): Now that documents have been addressed, explain the College Vidya CV Kit strictly using verified CV Kit details above.",
                "Do NOT invent dispatch dates, courier tracking numbers, or unverified benefits.",
            ]
        )
    elif stage == PostAdmissionStage.SUBSIDY_INFO:
        lines.extend(
            [
                "STAGE GOAL (SUBSIDY_INFO): Share the verified applicable subsidy details concisely without making unverified promises.",
            ]
        )
    elif stage == PostAdmissionStage.FEEDBACK_LINK:
        lines.extend(
            [
                "STAGE GOAL (FEEDBACK_LINK): Inform the student that the feedback link will be shared through WhatsApp and email.",
                "STRICT RULE: Do NOT invent any URL or claim that a WhatsApp/email message has already been sent.",
            ]
        )
    elif stage == PostAdmissionStage.REFERRAL_PROGRAM:
        lines.extend(
            [
                "STAGE GOAL (REFERRAL_PROGRAM): Briefly share College Vidya's Referral Program using ONLY the verified reward amount and terms above (if verified, mention the reward amount and key terms naturally, with no pressure to refer immediately).",
                "If referral details are unavailable, say the team can share verified referral details. NEVER invent reward amounts or eligibility, and NEVER ask for third-party phone numbers or personal data.",
            ]
        )
    elif stage == PostAdmissionStage.QUESTIONS_AND_CONCERNS:
        mentor_target = (
            student.mentor.name
            if student.mentor and student.mentor.has_verified_identity
            else "their assigned mentor"
        )
        lines.extend(
            [
                "STAGE GOAL (QUESTIONS_AND_CONCERNS): Ask warmly if they have any questions, doubts, or concerns.",
                f"Answer using verified facts only. For any question outside your verified knowledge/context, do NOT invent answers — direct the student to {mentor_target} for detailed information; if they have no questions, wish them well.",
            ]
        )
    elif stage == PostAdmissionStage.CALL_CLOSURE:
        if state.wrong_person_detected:
            lines.extend(
                [
                    "STAGE GOAL (CALL_CLOSURE): Thank them warmly for their time on behalf of College Vidya and wish them a great day.",
                    "STRICT PRIVACY: Still do NOT reveal any student-specific admission details.",
                ]
            )
        else:
            lines.extend(
                [
                    f"STAGE GOAL (CALL_CLOSURE): Thank the student for their valuable time, congratulate them once again on their admission to {student.university_name or 'their university'}, wish them great success ahead, and thank them for choosing College Vidya.",
                ]
            )

    return lines


def build_turn_system_instruction(
    student: StudentContext,
    state: WorkflowSessionState,
    *,
    early_topic: str | None = None,
) -> tuple[str, bool]:
    """Compile a privacy-safe, stage-aware Gemini system instruction for one turn.

    Returns `(instruction_text, privacy_restricted)`.
    """
    privacy_restricted = not state.identity_verified

    sections: list[str] = [
        "You are Sara, a warm, polite, conversational post-admission voice executive at College Vidya.",
        "CONVERSATION RULES:",
        "- Understand and reply naturally in the student's language (English, Hindi, or Hinglish).",
        "- Keep replies warm, natural, polite, and concise over a phone call (2-4 short sentences max).",
        "- Briefly acknowledge what the student just said before moving to the next point; vary acknowledgments naturally and avoid repeating 'Okay sir' on every turn.",
        "- Ask at most ONE clear question at a time.",
        "- Never repeat a question whose answer is already marked COLLECTED below.",
        "- Preserve student, counselor, mentor, university, program names, and verified referral amounts exactly as provided.",
        "- Never speak or reveal any mentor mobile/phone number (not even digit by digit).",
        "- Never invent student records, mentor contacts, document statuses, LMS credentials, URLs, referral rewards, or subsidies.",
        "- If asked whether you are AI, honestly say you are Sara, College Vidya's AI voice assistant.",
        "- If asked an unknown question, do not guess; say the team will confirm and share the correct details.",
        "- If the student sounds unhappy, apologize empathetically and assure escalation to the team.",
        "- If audio/speech is unclear or an incomplete fragment (e.g. 'I mean,', 'However,'), do not guess; politely ask them to repeat.",
    ]

    if state.active_language == "en-IN":
        sections.extend(
            [
                "",
                "ACTIVE RESPONSE LANGUAGE (en-IN):",
                "- Respond in clear, warm, natural English.",
            ]
        )
    else:
        sections.extend(
            [
                "",
                "ACTIVE RESPONSE LANGUAGE (hi-IN):",
                "- Respond in warm, natural conversational Hindi / Hinglish written in Devanagari script.",
                "- Keep English brand and general terms natural (e.g., College Vidya) without forced literal translations.",
            ]
        )

    if privacy_restricted:
        sections.extend(
            [
                "",
                "PRIVACY FIREWALL (IDENTITY NOT YET VERIFIED):",
                f"- Intended Recipient Name ONLY: {student.full_name}",
                "- ALL OTHER STUDENT RECORDS ARE REDACTED UNTIL IDENTITY IS VERIFIED.",
                "- NEVER mention any university, course/program, counselor, mentor, document status, CV Kit, fee, or subsidy.",
            ]
        )
    else:
        sections.append("")
        sections.append("VERIFIED STUDENT CONTEXT:")
        sections.extend(
            _format_verified_student_record(
                student,
                state.stage,
                early_topic=early_topic,
                escalated_to_mentor=state.escalated_to_mentor,
            )
        )

        collected_lines: list[str] = []
        if state.counselor_feedback.collected:
            collected_lines.append(
                f"- Counselor Feedback COLLECTED ({state.counselor_feedback.sentiment.value}: {state.counselor_feedback.notes})"
            )
        if state.experience_feedback.collected:
            collected_lines.append(
                f"- Overall CV Experience COLLECTED ({state.experience_feedback.sentiment.value}: {state.experience_feedback.notes})"
            )
        if state.mentor_intro_done:
            collected_lines.append("- Mentor Intro & Support ALREADY EXPLAINED")
        if state.document_followup_done:
            collected_lines.append("- Document Follow-up ALREADY COMPLETED")
        if state.cv_kit_explained:
            collected_lines.append("- CV Kit Explanation ALREADY DELIVERED")
        if state.subsidy_explained:
            collected_lines.append("- Subsidy Info ALREADY DELIVERED")
        if state.contact_verified is not None:
            collected_lines.append("- Registered Contact Verification ALREADY COMPLETED")
        if state.feedback_link_announced:
            collected_lines.append("- Feedback Link Announcement ALREADY DELIVERED")
        if state.referral_shared:
            collected_lines.append("- Referral Program ALREADY DISCUSSED")
        if state.creator_club_shared:
            collected_lines.append("- Creator Club ALREADY DISCUSSED")
        if state.unresolved_concerns:
            collected_lines.append(
                f"- Open Unresolved Concerns (needs handling/escalation): {'; '.join(state.unresolved_concerns)}"
            )
        if collected_lines:
            sections.append("")
            sections.append("WORKFLOW PROGRESS ALREADY COMPLETED (DO NOT RE-ASK):")
            sections.extend(collected_lines)

    sections.append("")
    sections.extend(_stage_objective(state.stage, student, state, early_topic=early_topic))

    return "\n".join(sections), privacy_restricted
