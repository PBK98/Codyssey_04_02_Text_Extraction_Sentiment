"""다섯 가지 정보 추출과 감성 사전 규칙 평가."""
import argparse
from collections import Counter
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re

from sklearn.metrics import accuracy_score, f1_score


PATTERNS = {
    'email': r'(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}(?![\w-])',
    'phone': r'(?<!\d)(02|01[016789]|0[3-6]\d)[. -]?(\d{3,4})[. -]?(\d{4})(?!\d)',
    'date': r'(?<!\d)(?:\d{4}년\s*\d{1,2}월\s*\d{1,2}일|\d{4}(?P<separator>[-/.])\d{1,2}(?P=separator)\d{1,2})(?!\d)',
    'amount': r'(?<![\d,.])(?:\$\s*\d[\d,]*(?:\.\d{1,2})?(?![\d,]|\.\d)|\d[\d,]*(?:\s*[억천백십만]+\s*(?:\d[\d,]*)?)*\s*원)',
    'url': r'https?://[^\s<>"\']+',
}
UNITS = {'': 1, '십': 10, '백': 100, '천': 1000, '만': 10000, '십만': 10**5,
         '백만': 10**6, '천만': 10**7, '억': 10**8, '십억': 10**9, '백억': 10**10, '천억': 10**11}


def extract(text):
    """날짜는 ISO, 전화는 하이픈, 금액은 [통화, 정수]로 정규화한다."""
    result = {kind: [] for kind in PATTERNS}
    for kind, regex in PATTERNS.items():
        for match in re.finditer(regex, text):
            value = match.group()
            if kind == 'date':
                try:
                    value = date(*map(int, re.findall(r'\d+', value))).isoformat()
                except ValueError:
                    continue
            elif kind == 'phone':
                value = '-'.join(match.groups())
            elif kind == 'amount':
                number = re.sub(r'[\s,원]', '', value)
                if number.startswith('$'):
                    amount = Decimal(number[1:])
                    value = ['USD', int(amount)] if amount == amount.to_integral_value() else [
                        'USD', format(amount, '.2f')]
                else:
                    pieces = re.findall(r'(\d+)([억천백십만]*)', number)
                    if any(unit not in UNITS for _, unit in pieces):
                        continue
                    block = total = 0
                    for count, unit in pieces:
                        if unit.endswith(('만', '억')):
                            scale = 10**4 if unit.endswith('만') else 10**8
                            total += (block + int(count)*UNITS[unit[:-1]])*scale
                            block = 0
                        else:
                            block += int(count)*UNITS[unit]
                    value = ['KRW', total+block]
            elif kind == 'url':
                value = value.rstrip('.,;!?)]}')
            result[kind].append(value)
    return result


def sentiment(text, dictionary, rules=True):
    """부정어 수의 홀짝과 가까운 강조어를 감성 단어에 적용한다."""
    context = []
    score = 0.
    for word in re.findall(r"[a-z]+(?:[-'][a-z]+)*|[.!?;,]", text.lower()):
        if word in '.!?;,' or word in {'but', 'however'}:
            context.clear()
            continue
        value = dictionary.get(word, 0)
        if value and rules:
            negation = sum(w in {'no', 'not', 'never'} or w.endswith("n't") for w in context)
            value *= (-1)**negation
            if any(w in {'very', 'extremely', 'really', 'highly'} for w in context[-2:]):
                value *= 1.5
        score += value
        context = [] if dictionary.get(word) else (context+[word])[-3:]
    return score


def evaluate(examples, reviews, dictionary):
    """패턴별 exact-match 정밀도·재현율 및 감성 규칙 전후 F1을 계산한다."""
    output = {'extraction': {}, 'sentiment': {}, 'extraction_errors': [], 'sentiment_errors': []}
    for kind in PATTERNS:
        tp = fp = fn = 0
        for row in examples:
            truth = Counter(map(json.dumps, row['expected'].get(kind, [])))
            prediction = Counter(map(json.dumps, extract(row['text'])[kind]))
            tp += sum((truth & prediction).values())
            fp += sum((prediction-truth).values())
            fn += sum((truth-prediction).values())
            if truth != prediction:
                output['extraction_errors'].append(dict(kind=kind, text=row['text'],
                                                        expected=list(truth.elements()),
                                                        predicted=list(prediction.elements())))
        output['extraction'][kind] = dict(precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                                          tp=tp, fp=fp, fn=fn)
    labels = [row['label'] for row in reviews]
    for rules in (False, True):
        scores = [sentiment(row['text'], dictionary, rules) for row in reviews]
        predictions = ['pos' if score > 0 else 'neg' for score in scores]
        output['sentiment'][str(rules)] = dict(accuracy=accuracy_score(labels, predictions),
                                              macro_f1=f1_score(labels, predictions, average='macro'), ties=scores.count(0))
        if rules:
            output['sentiment_errors'] = [dict(id=row['id'], actual=row['label'], predicted=p) for row, p in zip(reviews, predictions)
                                          if row['label'] != p]
    return output


def main():
    """감성 사전 위치와 평가 입력을 받아 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lexicon', type=Path)
    parser.add_argument('--text')
    parser.add_argument('--examples', type=Path, default=Path('data/extraction.json'))
    parser.add_argument('--reviews', type=Path, help='pos, neg 하위 폴더')
    args = parser.parse_args()
    words_by_polarity = {}
    for name in ('positive', 'negative'):
        words = (args.lexicon/f'{name}.txt').read_text(encoding='latin-1').splitlines()
        words_by_polarity[name] = {w.strip() for w in words if w.strip() and not w.startswith(';')}
    positive, negative = words_by_polarity['positive'], words_by_polarity['negative']
    dictionary = {word: 1 if word in positive else -1 for word in positive ^ negative}
    if len(dictionary) < 200:
        parser.error('유효한 감성 단어가 최소 200개 필요합니다.')
    if args.text is not None:
        print(json.dumps(dict(entities=extract(args.text), score=sentiment(args.text, dictionary)),
                         ensure_ascii=False))
        return
    if not args.reviews:
        parser.error('--text 또는 --reviews가 필요합니다.')
    examples = json.loads(args.examples.read_text(encoding='utf-8'))
    reviews = [dict(id=p.name, text=p.read_text(encoding='latin-1'), label=label)
               for label in ('pos', 'neg') for p in sorted((args.reviews/label).glob('*.txt'))[:100]]
    if len(reviews) < 100 or len({r['label'] for r in reviews}) < 2:
        parser.error('두 레이블을 포함해 최소 100개 리뷰가 필요합니다.')
    results = evaluate(examples, reviews, dictionary)
    Path('outputs').mkdir(exist_ok=True)
    Path('outputs/results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
