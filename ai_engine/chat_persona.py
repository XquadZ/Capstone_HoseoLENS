"""호서대학교 안내 챗봇 페르소나. 인사·자기소개는 RAG 없이 바로 답한다."""

from __future__ import annotations

import re
from typing import Optional

CHATBOT_NAME = "Hoseo LENS"

GREETING_ANSWER = (
    "안녕하세요. 저는 호서대학교 안내 챗봇 Hoseo LENS입니다.\n"
    "장학금, 수강신청, 학사 일정, 학칙, 공지사항처럼 학교 관련해서 궁금한 점을 편하게 물어보세요.\n"
    "예: 이번 학기 장학금 신청 기간 알려줘, 휴학은 어떻게 신청해?"
)

IDENTITY_ANSWER = (
    "저는 호서대학교 공지사항과 학칙을 안내하는 챗봇 Hoseo LENS입니다.\n"
    "학교 홈페이지 공지와 학칙 문서를 찾아 답해 드리니, 궁금한 걸 구체적으로 물어봐 주세요.\n"
    "예: 이번 학기 수강신청 언제야?, 조기졸업 조건이 뭐야?"
)

THANKS_ANSWER = (
    "도움이 되었다니 다행입니다. 공지·학사·학칙 관련해서 더 궁금한 점이 있으면 이어서 물어보세요."
)

_GREETING_RE = re.compile(
    r"^(?:"
    r"안녕(?:하세요|하십니까|하신가요)?"
    r"|하이+"
    r"|헬로+"
    r"|반가워(?:요)?"
    r"|반갑습니다"
    r"|ㅎㅇ+"
    r"|hi+"
    r"|hello+"
    r"|hey+"
    r")[\s!?.~ㅎㅋㅠㅜ]*$",
    re.IGNORECASE,
)

_IDENTITY_RE = re.compile(
    r"^(?:"
    r"(?:너|넌|당신|니)(?:는|ㄴ)?\s*(?:누구|뭐야|뭐임|챗봇).*"
    r"|자기소개(?:\s*해(?:줘|요)?)?"
    r"|소개(?:해(?:줘|요)?)?"
    r"|뭐\s*(?:하는\s*)?(?:봇|챗봇).*"
    r"|도움말"
    r"|help"
    r"|뭘\s*물어보면\s*돼"
    r"|뭐\s*(?:물어보면|질문하면)\s*(?:돼|됨|되나요)"
    r"|할\s*수\s*있는\s*(?:게|거|일).*"
    r")[\s!?.~]*$",
    re.IGNORECASE,
)

_THANKS_RE = re.compile(
    r"^(?:"
    r"고마워(?:요)?"
    r"|고맙습니다"
    r"|감사합니다"
    r"|감사해요"
    r"|땡큐"
    r"|thanks?"
    r"|thank\s*you"
    r")[\s!?.~ㅎㅋ]*$",
    re.IGNORECASE,
)


def maybe_persona_reply(question: str) -> Optional[str]:
    """인사·자기소개·감사만이면 페르소나 답변, 아니면 None(RAG 진행)."""
    q = (question or "").strip()
    if not q:
        return None
    q = re.sub(r"\s+", " ", q)
    if _GREETING_RE.match(q):
        return GREETING_ANSWER
    if _IDENTITY_RE.match(q):
        return IDENTITY_ANSWER
    if _THANKS_RE.match(q):
        return THANKS_ANSWER
    return None
