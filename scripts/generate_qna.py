"""OpenAI로 연말정산 가상 Q&A 데이터를 생성해 data/qna.jsonl 에 저장한다.

사용법:
    python scripts/generate_qna.py              # 카테고리당 20개
    python scripts/generate_qna.py --per 3      # 빠른 테스트용
"""
import argparse
import json
import sys
from pathlib import Path

import openai
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from config import DATA_PATH, OPENAI_MODEL  # noqa: E402

# (카테고리, id 접두어, 다룰 세부 주제)
CATEGORIES = [
    ("기본 개념·일정", "basic", "연말정산이란, 대상자, 진행 일정, 환급/추가납부가 생기는 이유, 결정세액 계산 흐름"),
    ("간소화 서비스·제출서류", "doc", "홈택스 간소화 자료 조회, 간소화에 없는 자료, 회사 제출 서류, 부양가족 자료제공 동의"),
    ("인적공제", "family", "기본공제 대상 요건(나이·소득), 부모님·형제·자녀 공제, 경로우대·장애인·부녀자·한부모 추가공제, 중복공제 금지"),
    ("신용카드 등 사용액", "card", "공제 문턱(총급여 25%), 신용카드·체크카드·현금영수증 공제율 차이, 전통시장·대중교통·문화비, 공제 제외 항목"),
    ("의료비", "med", "공제 문턱(총급여 3%), 본인·부양가족 의료비, 실손보험금 수령분, 안경·보청기, 난임·미숙아 의료비, 공제 안 되는 의료비"),
    ("교육비", "edu", "본인 대학원, 자녀 학원비·교복·체험학습비, 대학 등록금, 학자금 대출 상환, 공제 대상 아닌 교육비"),
    ("월세·주택자금", "house", "월세 세액공제 요건, 전세자금대출 원리금 상환, 주택청약저축 소득공제, 주택담보대출 이자 상환"),
    ("연금저축·IRP", "pension", "연금저축·IRP 세액공제 한도와 공제율, 중도 해지 시 불이익, ISA 만기 전환 추가 공제"),
    ("보험료·기부금", "ins", "보장성 보험료 세액공제, 장애인 전용 보험, 기부금 종류별 공제율, 고향사랑기부금"),
    ("맞벌이·중도퇴사·이직", "special", "맞벌이 부부 공제 몰아주기 전략, 중도 퇴사자 연말정산, 연중 이직 시 전 직장 원천징수영수증, 5월 종합소득세 신고로 보완"),
]

class QnA(BaseModel):
    question: str
    answer: str
    keywords: list[str]


class QnAList(BaseModel):
    items: list[QnA]

SYSTEM = """당신은 한국 근로소득자 연말정산 상담 데이터를 만드는 세무 상담 전문가입니다.
챗봇 학습용 가상 Q&A 데이터를 생성합니다.

작성 원칙:
- 질문은 실제 직장인이 쓸 법한 구어체로, 상황이 구체적이게 작성합니다. (예: "작년에 이직했는데 전 회사 자료는 어떻게 내요?")
- 같은 내용을 다르게 묻는 질문도 일부 섞되, 답변이 완전히 같은 항목은 만들지 않습니다.
- 답변은 3~6문장, 결론을 먼저 말하고 조건·예외·주의사항을 덧붙입니다.
- 공제율·한도 등 숫자는 일반적으로 알려진 제도를 바탕으로 작성하되, 해마다 바뀔 수 있는 수치에는 "(귀속연도에 따라 달라질 수 있음)"처럼 표시합니다.
- keywords 는 검색에 도움이 되는 핵심 단어 2~5개입니다."""


def generate_category(client: openai.OpenAI, name: str, topics: str, n: int) -> list[dict]:
    prompt = (
        f"카테고리: {name}\n세부 주제: {topics}\n\n"
        f"이 카테고리에 대한 연말정산 Q&A를 정확히 {n}개 만들어 주세요. 세부 주제를 고르게 다뤄 주세요."
    )
    response = client.chat.completions.parse(
        model=OPENAI_MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        response_format=QnAList,  # JSON 스키마로 출력 형식 강제
        max_completion_tokens=16000,
    )
    choice = response.choices[0]
    if choice.message.refusal:
        raise RuntimeError(f"[{name}] 요청이 거절되었습니다: {choice.message.refusal}")
    if choice.finish_reason == "length":
        raise RuntimeError(f"[{name}] 출력이 잘렸습니다. --per 값을 줄여 주세요.")
    return [item.model_dump() for item in choice.message.parsed.items]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per", type=int, default=20, help="카테고리당 생성할 Q&A 수")
    args = parser.parse_args()

    client = openai.OpenAI()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for name, prefix, topics in CATEGORIES:
        print(f"- {name} 생성 중...", flush=True)
        items = generate_category(client, name, topics, args.per)
        records += [{"id": f"{prefix}-{i:03d}", "category": name, **item} for i, item in enumerate(items, start=1)]
        print(f"  {len(items)}개 완료", flush=True)

    # 전부 성공했을 때만 덮어쓴다 (중간 실패로 기존 데이터가 날아가지 않도록)
    with DATA_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n총 {len(records)}개 Q&A를 {DATA_PATH} 에 저장했습니다.")


if __name__ == "__main__":
    try:
        main()
    except openai.AuthenticationError:
        sys.exit("API Key가 올바르지 않습니다. .env 의 OPENAI_API_KEY 를 확인하세요.")
    except openai.APIStatusError as e:
        sys.exit(f"API 오류 ({e.status_code}): {e.message}")
