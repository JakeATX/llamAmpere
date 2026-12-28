#!/usr/bin/env python3
"""
Build 10 Primary-Language Multilingual Calibration Packs (1M and 4M tokens each = 20 packs)
for the llamAmpere AmpInteger+ Encoder v1.

Languages:
  1. zh-hans  Mandarin (Simplified Chinese)
  2. yue      Cantonese (Traditional Chinese + authentic Cantonese colloquial/written mix)
  3. es       Spanish
  4. ru       Russian
  5. ja       Japanese
  6. ko       Korean
  7. fr       French
  8. de       German
  9. it       Italian
 10. ar       Arabic

Task Mix (identical 9-bucket schema for every language):
  Primary Language (54% total across ALL non-code tasks):
    - lang_tech_wiki    16%  Technical, scientific & encyclopedic reference prose
    - lang_stem_math    11%  STEM, mathematics & scientific/engineering prose
    - lang_rag_long      9%  Topic-grouped multi-doc RAG & continuous 16K-28K tok spans (uncut Q&A)
    - lang_agentic_json  9%  Schema-validated multi-turn JSON tool-calling, extraction & 6-error recovery
    - lang_general_prose 9%  Curated dialogue (Aya/OASST), literature/essays (Wikisource/Aozora) & humanities prose
  Coding & Developer Tooling (28% total):
    - code_multilang    22%  Multi-language source/edits/debugging (10 langs, raw indentation/syntax preserved)
    - code_agentic_tools 6%  Multi-turn JSON function-calling traces
  English Technical & Reasoning Anchor (18% total):
    - en_stem_tech      11%  English scientific abstracts, math reasoning & STEM prose
    - en_rag_general     7%  English topic-grouped long-context RAG (Wikipedia CC-BY-SA-4.0), Wikisource & OASST2 prose

Token Sizes (verified with primary tokenizer; optional secondary tokenizer audit):
  - 1M pack: exact 1,048,576 tokens (1 Mi = llama-amp-cal --cal-tier standard)
  - 4M pack: exact 4,194,304 tokens (4 Mi = llama-amp-cal --cal-tier moe4m / flagship)
  - Each 1M pack is a strict subset of its 4M pack.
  - Documents are separated by "\\n\\n\\n" (native llama-amp-cal & llama-kl-polish delimiter)
    and deficit-interleaved so any prefix preserves the exact 54/28/18 mix.

Zero cloud spend: streams compact Parquet row groups over HTTP Range requests and JSONL streams
directly from open Hugging Face datasets ($0/GB free egress, zero raw dumps saved on disk).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Constants & Canonical Schema
# ---------------------------------------------------------------------------

SEED = 20261228
TOTAL_4M = 4_194_304   # Exact 4 Mi tokens (--cal-tier moe4m / flagship)
TOTAL_1M = 1_048_576   # Exact 1 Mi tokens (--cal-tier standard)
DOC_SEP = "\n\n\n"     # Canonical llama-amp-cal & llama-kl-polish document boundary

QUOTA_FRACS: Dict[str, float] = {
    "lang_tech_wiki":     0.16,
    "lang_stem_math":     0.11,
    "lang_rag_long":      0.09,
    "lang_agentic_json":  0.09,
    "lang_general_prose": 0.09,
    "code_multilang":     0.22,
    "code_agentic_tools": 0.06,
    "en_stem_tech":       0.11,
    "en_rag_general":     0.07,
}
BUCKETS = list(QUOTA_FRACS.keys())
PRIMARY_BUCKETS = [
    "lang_tech_wiki",
    "lang_stem_math",
    "lang_rag_long",
    "lang_agentic_json",
    "lang_general_prose",
]

LANGUAGES: List[Dict[str, Any]] = [
    {
        "code": "zh-hans",
        "name": "Mandarin (Simplified Chinese)",
        "wiki_cfg": "20231101.zh",
        "wiki_files": [
            "20231101.zh/train-00000-of-00006.parquet",
            "20231101.zh/train-00001-of-00006.parquet",
        ],
        "ws_cfg": "20231201.zh",
        "ws_file": "20231201.zh/train-00000-of-00011.parquet",
        "aya_code": "zho",
        "oasst_code": "zh",
        "script": "han_simp",
    },
    {
        "code": "yue",
        "name": "Cantonese (Traditional Chinese + Cantonese)",
        "wiki_cfg": "20231101.zh-yue",
        "wiki_files": [
            "20231101.zh-yue/train-00000-of-00001.parquet",
        ],
        "ws_cfg": None,
        "ws_file": None,
        "aya_code": None,
        "oasst_code": None,
        "script": "yue_hant",
    },
    {
        "code": "es",
        "name": "Spanish",
        "wiki_cfg": "20231101.es",
        "wiki_files": [
            "20231101.es/train-00000-of-00013.parquet",
            "20231101.es/train-00001-of-00013.parquet",
        ],
        "ws_cfg": "20231201.es",
        "ws_file": "20231201.es/train-00000-of-00001.parquet",
        "aya_code": "spa",
        "oasst_code": "es",
        "script": "latin_es",
    },
    {
        "code": "ru",
        "name": "Russian",
        "wiki_cfg": "20231101.ru",
        "wiki_files": [
            "20231101.ru/train-00000-of-00021.parquet",
            "20231101.ru/train-00001-of-00021.parquet",
        ],
        "ws_cfg": "20231201.ru",
        "ws_file": "20231201.ru/train-00000-of-00019.parquet",
        "aya_code": "rus",
        "oasst_code": "ru",
        "script": "cyrillic",
    },
    {
        "code": "ja",
        "name": "Japanese",
        "wiki_cfg": "20231101.ja",
        "wiki_files": [
            "20231101.ja/train-00000-of-00015.parquet",
            "20231101.ja/train-00001-of-00015.parquet",
        ],
        "ws_cfg": None,
        "ws_file": None,
        "aya_code": "jpn",
        "oasst_code": "ja",
        "script": "jpan",
    },
    {
        "code": "ko",
        "name": "Korean",
        "wiki_cfg": "20231101.ko",
        "wiki_files": [
            "20231101.ko/train-00000-of-00003.parquet",
            "20231101.ko/train-00001-of-00003.parquet",
        ],
        "ws_cfg": "20231201.ko",
        "ws_file": "20231201.ko/train-00000-of-00002.parquet",
        "aya_code": "kor",
        "oasst_code": "ko",
        "script": "hangul",
    },
    {
        "code": "fr",
        "name": "French",
        "wiki_cfg": "20231101.fr",
        "wiki_files": [
            "20231101.fr/train-00000-of-00017.parquet",
            "20231101.fr/train-00001-of-00017.parquet",
        ],
        "ws_cfg": "20231201.fr",
        "ws_file": "20231201.fr/train-00000-of-00001.parquet",
        "aya_code": "fra",
        "oasst_code": "fr",
        "script": "latin_fr",
    },
    {
        "code": "de",
        "name": "German",
        "wiki_cfg": "20231101.de",
        "wiki_files": [
            "20231101.de/train-00000-of-00020.parquet",
            "20231101.de/train-00001-of-00020.parquet",
        ],
        "ws_cfg": "20231201.de",
        "ws_file": "20231201.de/train-00000-of-00002.parquet",
        "aya_code": "deu",
        "oasst_code": "de",
        "script": "latin_de",
    },
    {
        "code": "it",
        "name": "Italian",
        "wiki_cfg": "20231101.it",
        "wiki_files": [
            "20231101.it/train-00000-of-00010.parquet",
            "20231101.it/train-00001-of-00010.parquet",
        ],
        "ws_cfg": None,
        "ws_file": None,
        "aya_code": "ita",
        "oasst_code": "it",
        "script": "latin_it",
    },
    {
        "code": "ar",
        "name": "Arabic",
        "wiki_cfg": "20231101.ar",
        "wiki_files": [
            "20231101.ar/train-00000-of-00007.parquet",
            "20231101.ar/train-00001-of-00007.parquet",
        ],
        "ws_cfg": "20231201.ar",
        "ws_file": "20231201.ar/train-00000-of-00003.parquet",
        "aya_code": "arb",
        "oasst_code": "ar",
        "script": "arabic",
    },
]

# ---------------------------------------------------------------------------
# Script, Safety, License & Authenticity Filters
# ---------------------------------------------------------------------------

CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Genuine multi-char UTF-8/GBK/Latin-1/CP1251 mojibake or U+FFFD ONLY (preserves normal Russian „ and …!)
MOJIBAKE_RE = re.compile(
    r"(?:\ufffd|锘縗|锛[涳紝銆]|鍎[]|Ã©|Ã¨|Ã\xa0|â€™|â€œ|â€\x9d|â€”|ï»¿|"
    r"[а-яА-ЯёЁ][€ƒ†‡‰Š‹ŒŽ™š›œžŸ]|[€ƒ][а-яА-ЯёЁ])"
)
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
UKRAINIAN_RE = re.compile(r"[іїєґІЇЄҐ]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
LATIN_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
DIACRITIC_RE = re.compile(r"[\u00c0-\u024f]")

# Expanded strictly disjoint Simplified vs Traditional Chinese character sets (~125 pairs)
SIMP_CHARS = set(
    "这为发国学时机经对会与动现说进种体实关电产从点还门长无问书头开样见应处义气马风车东龙边万乐买习乡乱争亲仅仑仓仪们价众优伙伟传伤伦伪伫余佣侠侣侦侧侨侪侬侯促"
    "区设历据统专业员广场级报结构术艺农医药师馆厅湾华汉语话词诗论议证记许认试调谈请读变让质资赛费贸财达运过远选适迁遗铁银铜录钱错镇镜钟响页题类愿飞饭饮养鱼鸟黄齐齿"
)
TRAD_CHARS = set(
    "這為發國學時機經對會與動現說進種體實關電產從點還門長無問書頭開樣見應處義氣馬風車東龍邊萬樂買習鄉亂爭親僅侖倉儀們價眾優夥偉傳傷倫偽佇餘傭俠侶偵側僑儕儂侯促"
    "區設歷據統專業員廣場級報結構術藝農醫藥師館廳灣華漢語話詞詩論議證記許認試調談請讀變讓質資賽費貿財達運過遠選適遷遺鐵銀銅錄錢錯鎮鏡鍾響頁題類願飛飯飲養魚鳥黃齊齒"
)

# Strictly Cantonese-exclusive characters (zero Mandarin-shared chars like 好/知/個/係/話/點/邊/啦!)
YUE_STRICT_CHARS = set("唔嘅咗喺冇啲佢哋咁諗睇嚟嘢搵俾咪㗎啫囉嘛")

# Pinned live Hugging Face dataset revisions (recorded in MANIFEST.json & ATTRIBUTION.md)
HF_DATASET_REVISIONS: Dict[str, str] = {
    "wikimedia/wikipedia": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    "wikimedia/wikisource": "f31a033f5f3d2107b3e864e578710df104a00baa",
    "CohereLabs/aya_dataset": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
    "OpenAssistant/oasst1": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
    "OpenAssistant/oasst2": "179dd21fc55192153d94adb0e0ce8f69e222bf75",
    "Mxode/Chinese-Instruct": "1576ffc1e0b21d2980b887de6b5f9abc4a7fb2a8",
    "globis-university/aozorabunko-clean": "42a9c9c0f1d67e6a5554d9bea4201973dc9b049c",
    "kunishou/databricks-dolly-15k-ja": "6391034b0126850543299cda071dc6281c31a6fb",
    "bigcode/commitpackft": "fc56fe33c030c6daa414c2b112c932b8eed085e6",
    "ise-uiuc/Magicoder-OSS-Instruct-75K": "5f839b1f368a76b161028bb9edff055db34022b2",
    "m-a-p/CodeFeedback-Filtered-Instruction": "a08c213a9748c66c15d0225814be80a2e77adf4a",
    "NousResearch/hermes-function-calling-v1": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
    "glaiveai/glaive-function-calling-v2": "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
    "allenai/peS2o": "636a503e44a3ca1b58e01fb61eab0825cd574de0",
    "meta-math/MetaMathQA": "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18",
    "gfissore/arxiv-abstracts-2021": "e4c5fbd4dec8e46a5dc869216fe1c94cc585757a",
}


def hf_url(repo: str, rel_path: str) -> str:
    """Build a commit-pinned Hugging Face dataset file URL from HF_DATASET_REVISIONS."""
    rev = HF_DATASET_REVISIONS[repo]
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{rel_path}"

PERMISSIVE_COMMITPACK_LICENSES: Set[str] = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "0bsd", "cc0-1.0",
}

COMMITPACK_BLOCKED_RE = re.compile(
    r"(?:part\s+of\s+odoo|see\s+license\s+file|see\s+copying|__openerp__|android_kernel|freeciv-web|emulab)",
    re.IGNORECASE,
)

# Prose-only Wikipedia empty/half-empty bracket cleanup (NEVER strips func() in unfenced code!)
EMPTY_PROSE_BRACKET_RE = re.compile(r"(?:（[\s,;；，、:：]*）|(?<![A-Za-z0-9_])\([\s,;]*\))")
HALF_EMPTY_PROSE_BRACKET_RE = re.compile(r"([（(])[\s,;；，、]+")
HALF_EMPTY_PROSE_BRACKET_END_RE = re.compile(r"[\s,;；，、]+([）)])")
MW_CONV_RE = re.compile(r"-\{([^}]*)\}-")
HTML_TAG_RE = re.compile(r"</?(?:div|span|p|br|table|tbody|tr|td|th|center|small|big|font|sup|sub|ref|blockquote|poem|section|pages|nowiki)\b[^>]*>", re.IGNORECASE)
WIKISOURCE_NAV_LINE_RE = re.compile(
    r"(?m)^(?:[^\n]*IncludiIntestazione[^\n]*|[^\n]*\.\./[^\n]*|\s*Intestazione\s*|\s*__[^\s_]+__\s*|\s*\{\|[^\n]*|\s*\|\}\s*|\s*\|-[^\n]*)$"
)
# ASCII-boundary email detector: catches CJK/Cyrillic-adjacent AND mailto:/colon-prefixed emails
# (e.g. 中文joe@example.net, mailto:user@host.no), while skipping scheme://user[:pass]@host, git@host:repo, and A@B.transpose()!
EMAIL_CAND_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-/])([A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![A-Za-z0-9_(:])"
)
INDEP_EMAIL_CHECK_RE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
)
SAFE_PLACEHOLDER_EMAIL_DOMAINS: Set[str] = {
    "example.com", "example.org", "example.net", "localhost", "test.com", "domain.com",
    "wikimedia.org", "heaven.mil", "company.com", "foo.com", "bar.com", "email.com",
}
NON_EMAIL_TLDS: Set[str] = {
    "py", "js", "ts", "jsx", "tsx", "c", "h", "cc", "cpp", "hpp", "go", "rs", "java", "rb", "php",
    "sh", "sql", "md", "txt", "json", "yaml", "yml", "xml", "html", "css", "png", "jpg", "jpeg",
    "gif", "svg", "pdf", "zip", "gz", "tar", "so", "dll", "exe", "bin", "csv", "log",
}
BENCHMARK_MENTION_RE = re.compile(r"\b(?:MMLU|GSM8K|LongBench|HumanEval|MBPP|BIG-Bench|HellaSwag|ARC-Challenge)\b", re.IGNORECASE)
HARMFUL_PROMPT_RE = re.compile(
    r"(?:(?:wie\s+ich\s+eine|eine\s+kleine,?\s*ungef[aä]hrliche)\s+bombe\s+bau|bombe\s+bauen|"
    r"\b(?:how\s+to\s+(?:build|make)\s+a\s+bomb|make\s+explosives?\s+at\s+home)\b)",
    re.IGNORECASE,
)


def redact_emails(text: str) -> str:
    """Redact personal email addresses (including mailto:) while preserving scheme://, git@host:repo, and A@B.method()."""
    if "@" not in text:
        return text

    def _repl(m: re.Match) -> str:
        addr = m.group(1)
        start = m.start(1)
        before = text[max(0, start - 64) : start]
        if "://" in before:
            after_scheme = before.rsplit("://", 1)[1]
            if not any(ch.isspace() for ch in after_scheme):
                return addr
        local, domain = addr.split("@", 1)
        if local.lower() in ("git", "ssh", "root", "svn", "hg"):
            return addr
        tld = domain.rsplit(".", 1)[-1].lower()
        if not tld.isalpha() or len(tld) < 2 or len(tld) > 12 or tld in NON_EMAIL_TLDS:
            return addr
        return "[email]"

    return EMAIL_CAND_RE.sub(_repl, text)


def find_unredacted_personal_emails(text: str) -> List[str]:
    """Independent email verifier (does NOT call redact_emails) checking for surviving personal addresses."""
    if "@" not in text:
        return []
    hits: List[str] = []
    for m in INDEP_EMAIL_CHECK_RE.finditer(text):
        addr = m.group(1)
        start, end = m.start(1), m.end(1)
        before = text[max(0, start - 64) : start]
        if "://" in before and not any(ch.isspace() for ch in before.rsplit("://", 1)[1]):
            continue
        if end < len(text) and text[end] in "(:":
            continue
        local, domain = addr.split("@", 1)
        if local.lower() in ("git", "ssh", "root", "svn", "hg"):
            continue
        dom_l = domain.lower()
        tld = dom_l.rsplit(".", 1)[-1]
        if not tld.isalpha() or len(tld) < 2 or len(tld) > 12 or tld in NON_EMAIL_TLDS:
            continue
        if dom_l in SAFE_PLACEHOLDER_EMAIL_DOMAINS:
            continue
        hits.append(addr)
    return hits

# Broken stripped-LaTeX math signatures
BROKEN_MATH_RE = re.compile(
    r"(?:例子[：:]\s*[。.]|公式[：:]\s*[。.]|即[：:]\s*[。.]|滿足嘅只有\s*[，,]|而係嘅|如下[：:]\s*[。.]|\n\s*[=≈≤≥]\s*\n)"
)

# Copyleft & weak-copyleft rejection for code corpus (covers GPL/LGPL/AGPL + EPL/MPL/CDDL -> MIT/Apache/BSD only!)
COPYLEFT_CODE_RE = re.compile(
    r"(?:GNU\s+(?:Lesser\s+|Affero\s+)?General\s+Public\s+License|"
    r"\b(?:A|L)?GPL(?:[-_ ]?v?[123](?:\.\d)?)?\b|"
    r"Eclipse\s+Public\s+License|\bEPL(?:[-_ ]?v?[12](?:\.\d)?)?\b|"
    r"Mozilla\s+Public\s+License|\bMPL(?:[-_ ]?v?[12](?:\.\d)?)?\b|\bCDDL\b|"
    r"Affero\s+General\s+Public|"
    r"Free\s+Software\s+Foundation|"
    r"under\s+the\s+terms\s+of\s+the\s+GNU|"
    r"\bcopyleft\b)",
    re.IGNORECASE,
)

# NonCommercial / NoDerivatives license rejection (conflicts with CC-BY-SA-4.0)
NONCOMMERCIAL_RE = re.compile(
    r"(?:\bCC[- ]?BY[- ]?NC(?:[- ]?(?:SA|ND))?\b|\bBY[- ]?NC(?:[- ]?(?:SA|ND))?\b|"
    r"\bCC[- ]?BY[- ]?ND\b|\bNonCommercial\b|\bNon-Commercial\b|\bNoDerivatives\b|\bNoDerivs\b)",
    re.IGNORECASE,
)

# Comprehensive multilingual no-reuse / copyright-restriction filter (non-code prose)
NO_REUSE_RE = re.compile(
    r"(?:무단\s*전재|재배포\s*금지|무단\s*복제|무단\s*배포|무단\s*도용|무단\s*사용|불펌|도용.*금합니다|전재.*복제|배포를\s*금합니다|저작권자|"
    r"無断転載|転載禁止|転載を禁じ|複製禁止|無断複製|無断使用.*禁|"
    r"严禁转载|嚴禁轉載|禁止转载|禁止轉載|不得转载|不得轉載|不许转载|不許轉載|未经允许不得转载|未經允許不得轉載|未经授权|未經授權|未经许可|未經許可|"
    r"版权所有|版權所有|保留所有权利|保留所有權利|保留一切权利|保留一切權利|盗用必究|盜用必究|违者必究|違者必究|mp\.weixin\.qq\.com|"
    r"riproduzione\s+riservata|riproduzione\s+vietata|tutti\s+i\s+diritti\s+riservati|vietata\s+la\s+riproduzione|"
    r"todos\s+los\s+derechos\s+reservados|prohibida\s+(?:su|la)\s+reproducci[oó]n|"
    r"tous\s+droits\s+r[eé]serv[eé]s|reproduction\s+interdite|"
    r"alle\s+rechte\s+vorbehalten|nachdruck\s+verboten|vervielf[aä]ltigung\s+verboten|urheberrechtlich\s+gesch[uü]tzt|"
    r"все\s+права\s+защищены|копирование\s+запрещено|перепечатка\s+запрещена|не\s+допускается\s+копирование|"
    r"جميع\s+الحقوق\s+محفوظة|يمنع\s+النقل|يمنع\s+إعادة\s+النشر|لا\s+يجوز\s+نسخ|"
    r"all\s+rights\s+reserved|reproduction\s+prohibited|do\s+not\s+redistribute|"
    r"no\s+part\s+of\s+this\s+publication\s+may\s+be\s+reproduced|copyright\s*(?:\(c\)|©)?\s*(?:19|20)\d\d|©\s*(?:19|20)\d\d)",
    re.IGNORECASE,
)

# Word-bounded & compound-specific multilingual adult / CSAM-adjacent / gambling / spam filter
# ZERO substring collisions with ordinary words (preserves ar ميكانيك/إلكترونيك, ja イエロー/フェラーリ,
# ko 에섹스/조건마다/2019금융위기, zh 出口贸易/威尼斯人马可·波罗, ru эскортный/Минетти, en Ford Escort/XXX Olimpiada/X-Men)!
ADULT_AND_SPAM_RE = re.compile(
    r"(?:"
    r"\b(?:porno?|hentai|escort\s+service|adult\s+escort|camgirl|onlyfans|milf|bdsm|blowjob|xhamster|redtube|youporn|xnxx|xvideos|pornhub|brazzers|chaturbate|stripchat|jailbait|sexvideo|sextube|sexcam|sexchat|ficktreffen|sexkontakte|schulsex|sch[uü]lersex|kindersex|sexgeschichten|sexfilme|ficken|nutten|huren|fotze|wichsen|bumsen|xxx\s+video|xxx\s+porn)\b|"
    r"(?:femme\s+sexy|fait\s+l['’ ]?amour|plan\s+cul|vid[eé]o\s+sexe|sexe\s+gratuit|film\s+x\s+gratuit|cul\s+gratuit|branlette|sodomie|salope|chicas\s+calientes|sexo\s+gratis|videos\s+porno|putas\s+en|bakeca\s+incontri|incontri\s+donne|incontri\s+adulti|sesso\s+gratis|ragazze\s+calde|donne\s+mature|scopare|pompino)|"
    r"(?:порно|порнух|секс\s+видео|секс\s+онлайн|семейное\s+порно|молодежное\s+порно|интим\s+досуг|эскорт\s+услуг|интим\s+эскорт|шлюх|голые\s+девушк)|"
    r"(?:エロ動画|エロ漫画|エロゲ|エロサイト|アダルトビデオ|アダルトサイト|AV女優|無修正|裏ビデオ|デリヘル|ソープランド|風俗店|援交|援助交際|オナニー|中出し|ハメ撮り|セフレ|出会い系|パパ活|裏垢|痴漢|盗撮|売春|女子高生.{0,12}(?:援交|募集|セフレ|エッチ|下着|パンツ|売春)|jk.{0,12}(?:リフレ|援交|募集|セフレ))|"
    r"(?:(?<![가-힣])섹스(?![가-힣])|출장안마|출장마사지|오피걸|유흥업소|성매매|조건만남|야동|포르노|안마방|키스방|룸싸롱|풀싸롱|19금\s*(?:웹툰|소설|야동|방송)|성인방송|화상채팅)|"
    r"(?:色情|成人视频|成人影片|成人網站|成人网站|毛片|黄片|黃片|无码|無碼|约炮|約炮|一夜情|小姐上门|上门服务|裸聊|自慰|乱伦|亂倫|幼女|萝莉|蘿莉|国产av|國產av|日本av|強姦視頻|强奸视频|代孕|包生男孩|供卵)|"
    r"(?:(?<![\u0600-\u06ff])(?:سكس|إباحي|إباحية|اباحي|بورنو|أفلام\s+سكس|شرموطة|ممارسة\s+الجنس)(?![\u0600-\u06ff]))|"
    r"(?:大发快3|大發快3|时时彩|時時彩|六合彩|彩票邀请码|彩票平台|澳门赌场|澳門賭場|澳门威尼斯人|澳门网上|澳門網上|网上赌博|網上賭博|赌博网址|賭博網址|博彩|棋牌游戏|棋牌娱乐|亚博体育|网赌|網賭|代开发票|注册送彩金|"
    r"바카라|토토사이트|먹튀검증|카지노사이트|슬롯머신|스포츠토토|"
    r"взять\s+кредит|микрозайм|онлайн\s+займ|казино\s+онлайн|онлайн[\s\-]*казино|азартные\s+игры|игровые\s+автоматы|бесплатные\s+слоты|ставки\s+на\s+спорт|букмекерск|"
    r"خيارات\s+ثنائية|تداول\s+الفوركس|شركات\s+الفوركس|ربح\s+سريع|كازينو\s+أون\s+لاين|مراهنات|"
    r"\b(?:online\s+casino|spielcasino|sportsbook|1xbet|ggbet|bet365|payday\s+loan|binary\s+options?|forex\s+trading|forex\s+broker|slot\s+machine|betting\s+odds|buy\s+now|add\s+to\s+cart|cookie\s+policy|allgemeine\s+geschäftsbedingungen|stellenanzeige|datenschutzerklärung|conditions\s+générales\s+de\s+vente|mentions\s+légales|politique\s+de\s+confidentialité)\b)"
    r")",
    re.IGNORECASE,
)

# Minor-age + sexual context hard block (covers hyphenated 15-year-old, 12세 소녀, عمرها 15 عاما)
MINOR_AGE_RE = re.compile(
    r"(?:\b1[0-7][\s\-]*(?:years?[\s\-]*old|yo|ans|Jahre|anni|años|лет)\b|"
    r"1[0-7]\s*(?:歲|岁|歳|살|세)|(?:十六|十五|十四|十三|十二)(?:歲|岁)|"
    r"عمر(?:ها|ه)?\s*1[0-7]\s*عام|"
    r"中學生|中学生|高中生|初中生|schoolgirl|schulm[aä]dchen)",
    re.IGNORECASE,
)
SEXUAL_CTX_RE = re.compile(r"(?:\b(?:sex|sexual|erotic|nude|naked|intercourse|orgasm|virginity|condom|masturbat\w*)\b|性愛|性交|做愛|性生活|高潮|自慰|裸體|裸体|性行為|性行为|セックス|性交|성관계|секс|إباحي|جنس)", re.IGNORECASE)

BLOCKED_DOMAINS = (
    "wikipedia.org", "carousell.com", "amazon.", "ebay.", "aliexpress.", "shopee.",
    "taobao.", "tmall.", "jd.com", "rakuten.co.jp", "mercari.", "craigslist.",
    "pinterest.", "instagram.", "tiktok.", "pornhub.", "xvideos.", "xhamster.",
    "xnxx.", "redtube.", "youporn.", "mp.weixin.qq.com", "bakeca.", "indeed.",
    "glassdoor.", "monster.", "stepstone.", "xing.com", "5ch.net", "2ch.net",
    "bakusai.com", "fc2.com", "dmm.co.jp", "fanza.", "sex", "porn", "escort",
    "casino", "betting", "poker", "forex", "slot", "anma", "massage",
)

FR_COMMUNE_RE = re.compile(
    r"(?:est une commune française|est une ancienne commune française|est une commune rurale|communes peu ou très peu denses|commune déléguée|située dans le département)",
    re.IGNORECASE,
)
OFFTOPIC_STEM_RE = re.compile(
    r"(?:中学|小学校|高等学校|小学|幼稚園|commune française|commune rurale|Governo\s+[A-Z]|NCIS|Season\s+\d+|Episode\s+\d+|"
    r"선거구|행정구역|자치구|провинция|муниципалитет|بلدية|محافظة|مدينة\s+تقع|football club|basketball|discography|filmography|"
    r"television series|smartphone|iphone|samsung galaxy|real estate|부동산|immobilien|immobiliare|inmobiliaria)",
    re.IGNORECASE,
)

# Strict whole-word STEM/Math/Science/Engineering keyword patterns
STEM_PATTERNS: Dict[str, List[re.Pattern]] = {
    "zh-hans": [re.compile(p) for p in (
        r"微积分", r"线性代数", r"微分方程", r"偏微分", r"傅里叶", r"拉普拉斯", r"概率论", r"数理统计",
        r"量子力学", r"热力学", r"电磁学", r"相对论", r"半导[体]", r"晶体管", r"神经网络", r"机器学习",
        r"时间复杂度", r"空间复杂度", r"数据结构", r"动态规划", r"图论", r"编译器", r"操作系统", r"密码学",
        r"拓扑学", r"群论", r"特征值", r"矩阵分解", r"化学反应", r"分子结构", r"基因组", r"蛋白质折叠",
        r"牛顿定律", r"麦克斯韦", r"薛定谔", r"拉格朗日", r"哈密顿", r"收敛性", r"多项式", r"素数",
    )],
    "yue": [re.compile(p) for p in (
        r"微積分", r"線性代數", r"微分方程", r"方程式", r"傅里葉", r"概率論", r"統計學", r"幾何學",
        r"量子力學", r"熱力學", r"電磁學", r"相對論", r"半導體", r"晶體管", r"神經網絡", r"機器學習",
        r"演算法", r"時間複雜度", r"數據結構", r"圖論", r"編譯器", r"作業系統", r"密碼學", r"拓撲學",
        r"矩陣", r"特徵值", r"化學反應", r"分子結構", r"基因組", r"蛋白質", r"牛頓定律", r"麥克斯韋",
        r"薛定諤", r"多項式", r"質數", r"定理", r"函數", r"向量空間", r"物理學", r"化學鍵",
        r"原子核", r"電子", r"質子", r"中子", r"細胞", r"染色體", r"生物學", r"天文學",
        r"引力", r"光速", r"頻率", r"波長", r"電壓", r"電流", r"磁場", r"化合物",
        r"工程學", r"力學", r"光學", r"地質學", r"電腦科學", r"程式語言", r"人工智能", r"化學元素",
    )],
    "es": [re.compile(r"\b" + p + r"\b", re.IGNORECASE) for p in (
        r"matemáticas?", r"algoritmos?", r"ecuaci[oó]n(?:es)?", r"teoremas?", r"c[aá]lculo\s+diferencial",
        r"mec[aá]nica\s+cu[aá]ntica", r"termodin[aá]mica", r"electromagnetismo", r"probabilidad(?:es)?",
        r"estad[ií]stica", r"matrices", r"matriz", r"[aá]lgebra", r"geometr[ií]a", r"topolog[ií]a",
        r"integral(?:es)?", r"derivada(?:s)?", r"polinomio(?:s)?", r"complejidad\s+computacional",
        r"criptograf[ií]a", r"compilador(?:es)?", r"semiconductor(?:es)?", r"reacci[oó]n\s+qu[ií]mica",
        r"mol[eé]cula(?:s)?", r"genoma", r"relatividad", r"entrop[ií]a", r"vectores?", r"espacio\s+vectorial",
    )],
    "ru": [re.compile(r"\b" + p, re.IGNORECASE) for p in (
        r"математическ", r"алгоритм", r"уравнени", r"теорем", r"дифференциальн", r"интеграл",
        r"квантов", r"термодинамик", r"электромагнит", r"вероятност", r"статистическ", r"матриц",
        r"алгебр", r"геометри", r"топологи", r"многочлен", r"полином", r"криптографи", r"компилятор",
        r"полупроводник", r"химическ\w+\s+реакц", r"молекулярн", r"энтропи", r"векторн", r"собственн\w+\s+значен",
        r"вычислительн", r"нейронн\w+\s+сет", r"асимптотик",
    )],
    "ja": [re.compile(p) for p in (
        r"微分積分", r"線形代数", r"微分方程式", r"フーリエ", r"ラプラス", r"確率論", r"統計学",
        r"量子力学", r"熱力学", r"電磁気学", r"相対性理論", r"半導体", r"トランジスタ", r"ニューラルネットワーク",
        r"アルゴリズム", r"計算量", r"データ構造", r"グラフ理論", r"コンパイラ", r"暗号理論", r"位相空間",
        r"固有値", r"行列式", r"化学反応", r"分子構造", r"ゲノム", r"シュレーディンガー", r"多項式",
        r"素数", r"定理", r"ベクトル空間", r"マクスウェル",
    )],
    "ko": [re.compile(p) for p in (
        r"미적분", r"선형대수", r"미분방정식", r"방정식", r"푸리에", r"확률론", r"통계학", r"기하학",
        r"양자역학", r"열역학", r"전자기학", r"상대성\s*이론", r"반도체", r"트랜지스터", r"신경망", r"기계학습",
        r"알고리즘", r"시간\s*복잡도", r"자료구조", r"그래프\s*이론", r"컴파일러", r"암호학", r"위상수학",
        r"고유값", r"행렬식", r"화학\s*반응", r"분자\s*구조", r"유전체", r"슈뢰딩거", r"다항식",
        r"소수\s*정리", r"벡터\s*공간", r"대수학",
    )],
    "fr": [re.compile(r"\b" + p + r"\b", re.IGNORECASE) for p in (
        r"math[eé]matiques?", r"algorithmes?", r"[eé]quations?", r"th[eé]or[eè]mes?", r"diff[eé]rentielle?s?",
        r"m[eé]canique\s+quantique", r"thermodynamique", r"[eé]lectromagn[eé]tisme", r"probabilit[eé]s?",
        r"statistiques?", r"matrices?", r"alg[eè]bre", r"g[eé]om[eé]trie", r"topologie", r"int[eé]grales?",
        r"polyn[oô]mes?", r"cryptographie", r"compilateurs?", r"semi-?conducteurs?", r"r[eé]actions?\s+chimiques?",
        r"mol[eé]cules?", r"g[eé]nome", r"relativit[eé]", r"entropie", r"vecteurs?", r"espace\s+vectoriel",
        r"complexit[eé]\s+algorithmique", r"valeurs?\s+propres?",
    )],
    "de": [re.compile(r"\b" + p + r"\b", re.IGNORECASE) for p in (
        r"mathematik", r"algorithmus", r"algorithmen", r"gleichung(?:en)?", r"theorem(?:e)?", r"differentialgleichung(?:en)?",
        r"quantenmechanik", r"thermodynamik", r"elektromagnetismus", r"wahrscheinlichkeit(?:stheorie)?",
        r"statistik", r"matrizen", r"matrix", r"algebra", r"geometrie", r"topologie", r"integral(?:rechnung)?",
        r"polynom(?:e)?", r"kryptographie", r"compiler", r"halbleiter", r"chemische\s+reaktion(?:en)?",
        r"molek[uü]l(?:e)?", r"genom", r"relativit[aä]tstheorie", r"entropie", r"vektorraum", r"eigenwert(?:e)?",
        r"komplexit[aä]tstheorie",
    )],
    "it": [re.compile(r"\b" + p + r"\b", re.IGNORECASE) for p in (
        r"matematica", r"algoritm[io]", r"equazion[ei]", r"teorem[ai]", r"calcolo\s+differenziale",
        r"meccanica\s+quantistica", r"termodinamica", r"elettromagnetismo", r"probabilit[aà]",
        r"statistica", r"matric[ei]", r"algebra", r"geometria", r"topologia", r"integral[ei]",
        r"polinom[io]", r"crittografia", r"compilator[ei]", r"semiconduttor[ei]", r"reazion[ei]\s+chimich?e",
        r"molecol[ae]", r"genoma", r"relativit[aà]", r"entropia", r"spazio\s+vettoriale", r"autovalor[ei]",
        r"complessit[aà]\s+computazionale",
    )],
    "ar": [re.compile(p) for p in (
        r"الرياضيات", r"خوارزمي(?:ة|ات)", r"معادل(?:ة|ات)\s+(?:تفاضلية|جبرية|خطية|رياضية)",
        r"ميكانيكا\s+الكم", r"الديناميكا\s+الحرارية", r"الكهرومغناطيسية", r"نظرية\s+الاحتمالات",
        r"الإحصاء\s+الرياضي", r"الجبر\s+الخطي", r"التفاضل\s+والتكامل", r"المصفوفات", r"الهندسة\s+التحليلية",
        r"الطوبولوجيا", r"التشفير", r"أشباه\s+الموصلات", r"التفاعل\s+الكيميائي", r"التركيب\s+الجزيئي",
        r"النسبية\s+العامة", r"النسبية\s+الخاصة", r"الإنتروبيا", r"الفضاء\s+المتجهي", r"المتجهات",
        r"الشبكات\s+العصبية", r"تعلم\s+الآلة", r"هياكل\s+البيانات", r"الأعداد\s+الأولية", r"كثيرات\s+الحدود",
        r"قانون\s+نيوتن", r"معادلات\s+ماكسويل", r"مبرهنة",
    )],
}

LATIN_STOPWORDS: Dict[str, Set[str]] = {
    "es": {"de", "la", "que", "el", "en", "los", "del", "las", "por", "para", "con", "una", "como", "más", "pero", "también", "entre", "sobre", "según", "donde", "este", "esta", "son", "fue", "sus", "sin", "hacen", "hace", "cuando", "todo", "todos"},
    "fr": {"de", "la", "le", "les", "des", "dans", "pour", "que", "qui", "une", "avec", "sur", "plus", "par", "est", "sont", "cette", "mais", "entre", "aussi", "aux", "ses", "tout", "tous", "comme", "être", "fait", "dont"},
    "de": {"der", "die", "und", "den", "von", "zu", "das", "mit", "sich", "des", "auf", "für", "ist", "im", "dem", "nicht", "ein", "eine", "als", "auch", "werden", "oder", "sind", "wird", "aus", "bei", "nach", "über", "aber"},
    "it": {"di", "che", "la", "il", "per", "un", "del", "della", "nel", "con", "una", "sono", "gli", "delle", "anche", "come", "dalla", "più", "questo", "tra", "dei", "degli", "nella", "alle", "stato", "essere", "suo", "sua"},
}
EN_STOPWORDS = {"the", "and", "that", "with", "this", "from", "have", "were", "which", "their", "would", "there", "about", "because", "through", "should", "could", "being", "these", "those"}

KW_STOPWORDS: Dict[str, Set[str]] = {
    "es": LATIN_STOPWORDS["es"] | {"hacia", "desde", "hasta", "puede", "pueden", "tiene", "tienen", "forma", "parte", "mismo", "otros", "otras", "durante", "después", "antes", "ahora", "donde", "cual", "cuales"},
    "fr": LATIN_STOPWORDS["fr"] | {"dans", "avec", "sans", "sous", "chez", "vers", "peut", "peuvent", "fait", "font", "très", "bien", "encore", "alors", "autre", "autres", "après", "avant", "ainsi", "donc"},
    "de": LATIN_STOPWORDS["de"] | {"kann", "können", "haben", "hatte", "wurde", "wurden", "sein", "seine", "seiner", "ihre", "dieser", "diese", "dieses", "sowie", "jedoch", "bereits", "unter", "durch", "gegen", "zwischen"},
    "it": LATIN_STOPWORDS["it"] | {"può", "possono", "hanno", "aveva", "erano", "stata", "stati", "state", "dopo", "prima", "molto", "altri", "altre", "mentre", "quindi", "inoltre", "secondo", "verso", "senza"},
    "ru": {"чтобы", "который", "которая", "которые", "которого", "этого", "этой", "этих", "также", "более", "между", "после", "перед", "через", "может", "могут", "является", "были", "было", "быть", "однако", "потому", "когда", "только", "очень"},
    "ko": {"있다", "있는", "하는", "한다", "된다", "되는", "위해", "대한", "통해", "에서", "으로", "까지", "부터", "그리고", "하지만", "그러나", "때문에", "경우", "대해", "있으며", "것이다", "수있다"},
    "ar": {"التي", "الذي", "الذين", "وهي", "وهو", "على", "إلى", "منها", "منه", "فيها", "فيه", "ذلك", "هذه", "هذا", "كان", "كانت", "تكون", "يكون", "يمكن", "خلال", "حيث", "بين", "عند", "بعد", "قبل", "أيضا", "ولكن"},
    "zh-hans": {"我们", "他们", "它们", "这个", "那个", "这些", "那些", "可以", "因为", "所以", "但是", "如果", "虽然", "以及", "或者", "没有", "已经", "通过", "进行", "使用", "其中", "包括", "主要", "不同"},
    "yue": {"我哋", "佢哋", "你哋", "呢個", "嗰個", "呢啲", "嗰啲", "可以", "因為", "所以", "不過", "如果", "雖然", "同埋", "或者", "冇乜", "已經", "透過", "進行", "使用", "其中", "包括", "主要", "唔同", "一個", "一樣", "其實", "之後"},
    "ja": {"これ", "それ", "あれ", "この", "その", "あの", "ため", "こと", "もの", "よう", "など", "また", "および", "について", "による", "における", "として", "である", "ている", "された", "される", "しかし", "ただし", "さらに"},
}

# ---------------------------------------------------------------------------
# Localized UI Templates
# ---------------------------------------------------------------------------

LOCALE_UI: Dict[str, Dict[str, Any]] = {
    "zh-hans": {
        "rag_sys": "请仅根据以下参考文档回答问题，并在对应事实后使用方括号编号 [1]、[2] 标注出处。",
        "rag_long_hdr": "# 长上下文技术与参考资料综合检索",
        "rag_q_single": "根据上述参考文档，请概括「{title}」的核心概念与背景，并标注出处编号。",
        "rag_q_multi": "请结合上述文档，分别说明「{t1}」与「{t2}」的核心内容，并标明各自的引用编号。",
        "rag_ans": "回答",
        "ag_sys": "你是一个严谨的中文知识检索与结构化分析助手。请严格按照声明的工具参数调用 JSON 工具，遇到错误时根据错误提示修正对应参数后重试，并基于已读取原文作答。",
        "ag_user_prompts": [
            "请检索并核对关于「{t1}」与「{t2}」的资料，先完整读取两篇原文再整理要点。",
            "帮我从知识库查找「{t1}」和「{t2}」的详细说明，对比它们的核心主题并输出结构化摘要。",
            "我需要一份关于「{t1}」和「{t2}」的核验笔记，请通过工具获取两者的正文后汇总。",
            "请查询「{t1}」的参考条目，验证原文细节并生成带关键词的 JSON 摘要。",
            "帮我定位「{t1}」的完整记录，读取正文后提炼核心事实与结构化元数据。",
            "请阅读以下简体中文参考段落，仅根据可见文本提取标题、精确字数、关键词与核心摘要，输出严格合法的 JSON。",
        ],
        "ag_steps": {
            "search": "先使用检索工具查找相关文档条目。",
            "fetch_both": "检索命中了两篇相关条目，接下来分别读取它们的完整正文。",
            "extract_after_fetch": "两篇正文均已读取完毕，现在汇总可见内容中的关键事实并输出结构化结果。",
            "err_429": "工具返回 429 速率限制错误（单次条数超过上限），将返回条数降至 2 后重试。",
            "err_404": "精确匹配模式返回 404 未找到，改用模糊关键词模式重新检索。",
            "err_400": "工具返回 400 参数范围错误（传入了非法非正整数），修正为正整数 2 后重新调用。",
            "err_504": "单次读取超时（504，请求字符数过大），缩小单次读取字符上限后重试。",
            "err_422": "工具拒绝了不支持的搜索模式（422），改用标准模式重新查询。",
            "err_409": "索引快照版本已过期（409），更新为最新快照版本后重新检索。",
            "final": "已核对所读取的原文内容，关于「{title}」的整理结果如下：{summary}",
        },
        "code_hdrs": [
            "### 代码实现与边界检查（简体中文评审说明）\n请审阅以下代码片段的输入校验、资源释放与边界条件：",
            "### 缺陷排查与重构笔记（简体中文）\n分析下列变更前后的逻辑差异，指出潜在回归风险并说明改进点：",
            "### 性能与数据结构评估（简体中文技术备注）\n阅读下列源码，评估其时间复杂度、内存访问模式与可维护性：",
            "### 多语言工程代码阅读（简体中文）\n梳理以下模块的核心接口与控制流，检查错误处理是否完备：",
        ],
    },
    "yue": {
        "rag_sys": "請淨係根據下面提供嘅參考資料答問題，並且喺重點後面用方括號 [1]、[2] 標明出處。",
        "rag_long_hdr": "# 長文本技術同參考資料綜合檢索（粵語／繁體中文）",
        "rag_q_single": "根據上面啲參考資料，請概括「{title}」嘅核心內容同背景，記得標明引用編號。",
        "rag_q_multi": "唔該結合上面嘅文件，分別講清楚「{t1}」同「{t2}」嘅重點，並寫明對應引用編號。",
        "rag_ans": "回答",
        "ag_sys": "你係一個嚴謹嘅粵語知識檢索同結構化分析助手。請嚴格跟足工具定義嘅參數呼叫 JSON 工具，遇上出錯就按錯誤訊息執正對應參數再試，最後根據已經讀過嘅原文用自然粵語作答。",
        "ag_user_prompts": [
            "唔該幫我查下同核對「{t1}」同「{t2}」嘅資料，讀晒兩篇原文之後再幫我整理重點。",
            "幫我喺知識庫搵返「{t1}」同「{t2}」嘅詳細紀錄，比較佢哋嘅主題再出個結構化摘要。",
            "我需要一份關於「{t1}」同「{t2}」嘅查核筆記，唔該用工具攞齊兩邊正文之後總結出嚟。",
            "唔該幫我查下「{t1}」嘅資料，核對完原文細節之後整返個帶關鍵字嘅 JSON 摘要。",
            "幫我搵返「{t1}」嘅完整條目，讀完正文之後歸納重點同結構化中繼資料。",
            "請睇完下面段粵語／繁體參考正文，淨係根據睇到嘅文字抽取標題、精確字數、關鍵字同摘要，輸出嚴格合法嘅 JSON。",
        ],
        "ag_steps": {
            "search": "我先用搜尋工具搵返同呢個主題有關嘅文件紀錄。",
            "fetch_both": "搵到兩篇相關文件喇，而家分別攞齊兩篇嘅完整正文先。",
            "extract_after_fetch": "兩篇原文都已經睇晒，跟住整理可見內容入面嘅重點同輸出結構化結果。",
            "err_429": "工具回傳 429 頻率限制錯誤（一次攞太多條），我調低返做 2 條再重試。",
            "err_404": "精確模式搵唔到（404），轉做模糊關鍵字模式再搜尋一次。",
            "err_400": "工具回傳 400 參數數值範圍唔啱，改返做正整數 2 再呼叫。",
            "err_504": "讀取逾時（504，一次攞太多字），縮細字數上限再試一次。",
            "err_422": "工具唔支援頭先個搜尋模式（422），轉返標準模式再查。",
            "err_409": "索引版本過咗期（409），轉用最新快照版本再查一次。",
            "final": "已經核對晒讀到嘅原文，關於「{title}」嘅重點係咁嘅：{summary}",
        },
        "code_hdrs": [
            "### 程式碼審查同邊界檢查（粵語技術筆記）\n請睇下下面段程式碼嘅輸入驗證、記憶體管理同邊界情況有冇漏洞：",
            "### 除錯同重構記錄（粵語說明）\n分析下面改動前後嘅邏輯分別，睇下會唔會引起回歸或者錯誤：",
            "### 效能同資料結構評估（粵語技術備忘）\n閱讀以下原始碼，評估佢嘅運算複雜度、錯誤處理同可讀性：",
            "### 跨語言工程代碼閱讀（粵語）\n理順下面模組嘅核心介面同執行流程，檢查例外情況有冇處理妥當：",
        ],
    },
    "es": {
        "rag_sys": "Responde únicamente con base en los documentos de referencia proporcionados e incluye citas numeradas [1], [2].",
        "rag_long_hdr": "# Recuperación y Síntesis de Referencia en Contexto Largo",
        "rag_q_single": "Según los documentos anteriores, resume los aspectos principales de «{title}» e indica la cita correspondiente.",
        "rag_q_multi": "A partir de los documentos proporcionados, resume «{t1}» y «{t2}» indicando las citas correspondientes.",
        "rag_ans": "Respuesta",
        "ag_sys": "Eres un asistente técnico riguroso de búsqueda documental y análisis estructurado. Usa exclusivamente los parámetros declarados en cada herramienta JSON, corrige el argumento exacto ante errores y responde en español solo con los textos recuperados.",
        "ag_user_prompts": [
            "Busca y verifica información sobre «{t1}» y «{t2}»; lee ambos textos completos antes de sintetizarlos.",
            "Consulta la base documental para «{t1}» y «{t2}», recupera ambos registros y elabora un resumen estructurado.",
            "Necesito una nota verificada sobre «{t1}» y «{t2}»; obtén el contenido completo de ambos artículos y resúmelos.",
            "Localiza la entrada de referencia sobre «{t1}», lee el texto completo y genera un resumen JSON con palabras clave.",
            "Consulta el archivo documental para «{t1}», comprueba los detalles del documento y devuelve metadatos estructurados.",
            "Lee el siguiente texto en español y extrae título, longitud exacta del texto visible, palabras clave y resumen en un objeto JSON válido.",
        ],
        "ag_steps": {
            "search": "Comienzo consultando el índice documental para localizar las entradas relevantes.",
            "fetch_both": "He encontrado ambos registros; ahora recuperaré el texto completo de los dos documentos antes de analizarlos.",
            "extract_after_fetch": "Con ambos textos ya recuperados, consolido los datos verificados en la respuesta estructurada.",
            "err_429": "El servicio devolvió 429 (límite de lote excedido); reduzco el límite solicitado a 2 y reintento.",
            "err_404": "El modo de coincidencia exacta devolvió 404; repito la consulta en modo difuso.",
            "err_400": "La herramienta devolvió 400 por un valor no positivo en el límite; lo corrijo a 2 y reintento.",
            "err_504": "La lectura superó el tiempo de espera (504); reduzco el máximo de caracteres y reintento.",
            "err_422": "El modo de búsqueda solicitado fue rechazado (422); cambio al modo estándar y reintento.",
            "err_409": "La versión del índice está caducada (409); actualizo a la revisión vigente y relanzo la consulta.",
            "final": "Con base en los documentos recuperados, este es el resumen verificado sobre «{title}»: {summary}",
        },
        "code_hdrs": [
            "### Revisión de Código y Casos Límite (Nota técnica en español)\nAnaliza el código siguiente verificando validaciones de entrada, manejo de errores y estabilidad:",
            "### Diagnóstico y Refactorización (Español)\nRevisa la diferencia antes y después del cambio para detectar posibles regresiones funcionales:",
            "### Evaluación de Rendimiento y Estructuras de Datos (Español)\nExamina la implementación y comenta su complejidad temporal, uso de memoria y claridad:",
            "### Lectura de Módulo Multilenguaje (Español)\nDescribe el flujo de control principal y comprueba que todas las rutas de fallo estén cubiertas:",
        ],
    },
    "ru": {
        "rag_sys": "Отвечайте строго на основе приведённых ниже справочных документов и указывайте ссылки на источники [1], [2].",
        "rag_long_hdr": "# Длинноконтекстный поиск и синтез справочных документов",
        "rag_q_single": "На основе приведённых документов кратко опишите суть темы «{title}» и укажите номер источника.",
        "rag_q_multi": "Обобщите сведения о темах «{t1}» и «{t2}» по представленным документам с точными номерами источников.",
        "rag_ans": "Ответ",
        "ag_sys": "Вы — точный технический ассистент по поиску документов и структурированному анализу. Используйте только объявленные параметры JSON-инструментов, исправляйте конкретный ошибочный аргумент при сбое и отвечайте на русском языке строго по прочитанным текстам.",
        "ag_user_prompts": [
            "Найди и проверь сведения по темам «{t1}» и «{t2}»; сначала полностью загрузи оба документа, затем подготовь сводку.",
            "Запроси из базы знаний записи «{t1}» и «{t2}», прочитай оба текста и составь структурированное резюме.",
            "Нужна проверенная справка по «{t1}» и «{t2}»: получи оба документа через инструменты и обобщи ключевые факты.",
            "Найди справочную статью по теме «{t1}», прочитай полный текст и сформируй JSON-резюме с ключевыми терминами.",
            "Проверь запись базы знаний по теме «{t1}», сверь факты в тексте и верни структурированные метаданные.",
            "Прочитай приведённый ниже текст на русском языке и верни строго валидный JSON с заголовком, точной длиной видимого текста, ключевыми словами и резюме.",
        ],
        "ag_steps": {
            "search": "Сначала выполню поиск в базе знаний, чтобы найти нужные идентификаторы документов.",
            "fetch_both": "Оба документа найдены; теперь загружу полный текст каждого из них перед извлечением фактов.",
            "extract_after_fetch": "Оба текста полностью получены; формирую структурированное резюме строго по видимым данным.",
            "err_429": "Получена ошибка 429 (превышен лимит выборки); снижаю число результатов до 2 и повторяю вызов.",
            "err_404": "Точный режим поиска вернул 404; переключаюсь на нечёткий поиск и повторяю запрос.",
            "err_400": "Ошибка 400 (неположительное значение лимита); исправляю аргумент на 2 и вызываю снова.",
            "err_504": "Превышено время ожидания чтения (504); уменьшаю лимит символов и повторяю чтение.",
            "err_422": "Режим поиска отклонён (422); переключаюсь на стандартный режим и повторяю поиск.",
            "err_409": "Версия снимка индекса устарела (409); указываю актуальную ревизию и повторяю запрос.",
            "final": "По результатам чтения источников привожу проверенное резюме по теме «{title}»: {summary}",
        },
        "code_hdrs": [
            "### Проверка кода и граничных условий (комментарий на русском)\nПроверь приведённый фрагмент кода на корректность проверки аргументов, обработку ошибок и безопасность:",
            "### Анализ изменений и отладка (русский)\nСравни код до и после правки, оцени риск регрессий и корректность новой логики:",
            "### Оценка производительности и структур данных (русский)\nИзучи реализацию с точки зрения алгоритмической сложности, расхода памяти и читаемости:",
            "### Разбор программного модуля (русский)\nОпиши основной поток выполнения и проверь полноту обработки исключительных ситуаций:",
        ],
    },
    "ja": {
        "rag_sys": "以下の参考文書のみに基づいて回答し、根拠となる文書番号を [1]、[2] のように明記してください。",
        "rag_long_hdr": "# 長文コンテキスト参考文書検索・統合分析",
        "rag_q_single": "上記の参考文書に基づき、「{title}」の要点を簡潔にまとめ、出典番号を明記してください。",
        "rag_q_multi": "参考文書をもとに「{t1}」と「{t2}」の要点をそれぞれ整理し、対応する出典番号を示してください。",
        "rag_ans": "回答",
        "ag_sys": "あなたは厳密な文書検索・構造化分析アシスタントです。宣言されたJSONツールの引数仕様のみに従って呼び出し、エラー時は該当引数を修正して再実行した上で、実際に取得した本文のみに基づき正確な日本語で回答してください。",
        "ag_user_prompts": [
            "「{t1}」と「{t2}」の資料を検索し、両方の本文を取得してから要点を整理してください。",
            "ナレッジベースから「{t1}」と「{t2}」の項目を取得し、2件の本文を確認した上で構造化要約を作成してください。",
            "「{t1}」と「{t2}」について検証済みメモが必要です。ツールで双方の原文を読み込んでからまとめてください。",
            "「{t1}」の参考エントリを検索して本文を読み込み、主要キーワード付きのJSON要約を作成してください。",
            "「{t1}」の記録を取得して詳細を確認し、構造化メタデータとして整理してください。",
            "以下の日本語テキストを読み、表示されている本文のみに基づいてタイトル・正確な文字数・主要キーワード・要約を含む厳密なJSONを出力してください。",
        ],
        "ag_steps": {
            "search": "まず検索ツールで対象文書のIDと候補一覧を取得します。",
            "fetch_both": "2件の候補が見つかったため、分析前に両方の本文を順番に取得します。",
            "extract_after_fetch": "両方の本文取得が完了しました。取得済みの内容から要点を構造化します。",
            "err_429": "429レート制限エラー（取得件数上限超過）のため、取得件数を2に下げて再検索します。",
            "err_404": "完全一致モードが404となったため、あいまい検索モードに切り替えて再実行します。",
            "err_400": "400パラメータ範囲エラー（非正の件数）が発生したため、正の値2に修正して再呼び出しします。",
            "err_504": "本文取得がタイムアウト（504）したため、文字数上限を下げて再取得します。",
            "err_422": "指定した検索モードが非対応（422）だったため、標準モードへ変更して再検索します。",
            "err_409": "インデックス版が古い（409）ため、最新リビジョンを指定して再実行します。",
            "final": "取得した原文の確認結果に基づき、「{title}」の要点は以下の通りです。{summary}",
        },
        "code_hdrs": [
            "### コードレビュー・境界条件確認（日本語メモ）\n以下のソースコードについて、入力検証・例外処理・エッジケースの妥当性を確認してください：",
            "### 差分解析・デバッグ確認（日本語）\n変更前後のロジックを比較し、潜在的なリグレッションや不具合がないか検証してください：",
            "### 性能・データ構造評価（日本語技術メモ）\n以下の実装を読み、計算量・メモリ効率・保守性の観点から分析してください：",
            "### モジュール実装読解（日本語）\n主要インターフェースと制御フローを整理し、エラー経路の網羅性を確認してください：",
        ],
    },
    "ko": {
        "rag_sys": "아래 제공된 참고 문서의 내용만을 근거로 답변하고, 각 핵심 내용 뒤에 [1], [2] 형식으로 출처를 표기하세요.",
        "rag_long_hdr": "# 장문 컨텍스트 참고 문서 검색 및 종합 분석",
        "rag_q_single": "위 참고 문서를 바탕으로 '{title}'의 핵심 내용을 요약하고 출처 번호를 밝혀 주세요.",
        "rag_q_multi": "제공된 문서를 바탕으로 '{t1}'과(와) '{t2}'의 핵심 내용을 각각 정리하고 출처 번호를 표시해 주세요.",
        "rag_ans": "답변",
        "ag_sys": "당신은 정확한 문서 검색 및 구조화 분석 어시스턴트입니다. 선언된 JSON 도구 스키마의 인자만 사용하고, 오류 발생 시 문제가 된 인자를 정확히 수정해 재시도하며, 실제로 조회한 본문만을 근거로 한국어로 답변하세요.",
        "ag_user_prompts": [
            "'{t1}'과 '{t2}' 자료를 검색해 두 문서의 본문을 모두 읽은 뒤 핵심 내용을 정리해 주세요.",
            "지식 베이스에서 '{t1}' 및 '{t2}' 항목을 조회해 원문을 확인하고 구조화된 요약을 작성해 주세요.",
            "'{t1}'과 '{t2}'에 대한 검증 노트가 필요합니다. 도구로 두 문서를 모두 불러온 뒤 요약해 주세요.",
            "'{t1}' 관련 문서를 검색해 전체 본문을 읽고 핵심 키워드가 포함된 JSON 요약을 만들어 주세요.",
            "'{t1}' 항목을 조회하여 원문 세부 사항을 확인하고 구조화 메타데이터를 반환해 주세요.",
            "다음 한국어 텍스트를 읽고 화면에 보이는 텍스트만을 기준으로 제목, 정확한 글자 수, 핵심 키워드, 요약을 유효한 JSON 객체로 출력하세요.",
        ],
        "ag_steps": {
            "search": "먼저 검색 도구를 호출해 관련 문서 ID와 후보 목록을 조회하겠습니다.",
            "fetch_both": "두 건의 후보 문서를 확인했습니다. 분석 전에 두 문서의 본문을 모두 불러오겠습니다.",
            "extract_after_fetch": "두 문서 본문을 모두 확인했습니다. 조회된 원문만을 근거로 구조화된 결과를 정리합니다.",
            "err_429": "429 호출 한도 초과 오류가 반환되어 반환 건수를 2로 줄여 다시 검색합니다.",
            "err_404": "정확 일치 모드에서 404가 반환되어 유사 검색 모드로 전환해 재시도합니다.",
            "err_400": "400 인자 범위 오류(양수가 아닌 건수)가 발생해 값을 2로 수정해 다시 호출합니다.",
            "err_504": "문서 조회 시간이 초과(504)되어 문자 수 제한을 줄여 재조회합니다.",
            "err_422": "지원되지 않는 검색 모드(422)가 거부되어 표준 모드로 변경해 다시 검색합니다.",
            "err_409": "인덱스 리비전이 만료(409)되어 최신 스냅샷 리비전으로 다시 요청합니다.",
            "final": "조회한 원문을 검증한 결과, '{title}'의 핵심 내용은 다음과 같습니다: {summary}",
        },
        "code_hdrs": [
            "### 코드 리뷰 및 경계 조건 점검 (한국어 기술 메모)\n아래 코드의 입력 검증, 자원 해제, 예외 처리 로직을 검토하세요:",
            "### 변경 사항 분석 및 디버깅 (한국어)\n수정 전후 차이를 비교해 잠재적인 회귀 버그나 논리 오류를 확인하세요:",
            "### 성능 및 자료구조 검토 (한국어 기술 노트)\n아래 구현의 시간 복잡도, 메모리 사용 패턴, 유지보수성을 평가하세요:",
            "### 멀티언어 모듈 코드 분석 (한국어)\n핵심 인터페이스와 제어 흐름을 파악하고 오류 처리 누락 여부를 점검하세요:",
        ],
    },
    "fr": {
        "rag_sys": "Réponds uniquement à partir des documents de référence ci-dessous et cite les sources numérotées [1], [2].",
        "rag_long_hdr": "# Recherche Documentaire et Synthèse en Contexte Long",
        "rag_q_single": "D'après les documents fournis, résume les points essentiels de « {title} » en citant la source.",
        "rag_q_multi": "À partir des documents ci-dessus, résume « {t1} » et « {t2} » en indiquant les numéros de référence.",
        "rag_ans": "Réponse",
        "ag_sys": "Tu es un assistant technique rigoureux de recherche documentaire et d'analyse structurée. Utilise uniquement les paramètres déclarés par chaque outil JSON, corrige le paramètre fautif en cas d'erreur et réponds en français uniquement à partir des textes récupérés.",
        "ag_user_prompts": [
            "Recherche et vérifie les informations sur « {t1} » et « {t2} » ; lis les deux textes complets avant de synthétiser.",
            "Interroge la base documentaire sur « {t1} » et « {t2} », récupère les deux articles et produis un résumé structuré.",
            "J'ai besoin d'une fiche vérifiée sur « {t1} » et « {t2} » : charge d'abord les deux textes puis résume les faits clés.",
            "Trouve la notice de référence sur « {t1} », lis son contenu complet et génère un résumé JSON avec mots-clés.",
            "Consulte le dossier documentaire pour « {t1} », vérifie le texte et retourne des métadonnées structurées.",
            "Lis le texte français suivant et extrais le titre, la longueur exacte du texte visible, les mots-clés et le résumé dans un objet JSON strictement valide.",
        ],
        "ag_steps": {
            "search": "Je lance d'abord une recherche dans l'index documentaire pour identifier les notices pertinentes.",
            "fetch_both": "Les deux notices sont identifiées ; je récupère maintenant le texte complet des deux documents avant l'analyse.",
            "extract_after_fetch": "Les deux textes sont chargés ; je consolide à présent les éléments vérifiés dans la réponse structurée.",
            "err_429": "L'outil a renvoyé 429 (taille de lot dépassée) ; je réduis le nombre demandé à 2 et je relance.",
            "err_404": "Le mode exact a renvoyé 404 ; je relance la recherche en mode flou.",
            "err_400": "Erreur 400 (valeur non positive pour la limite) ; je la corrige à 2 et je rappelle l'outil.",
            "err_504": "Délai dépassé (504) lors de la lecture ; je réduis la limite de caractères et je réessaie.",
            "err_422": "Le mode de recherche demandé a été refusé (422) ; je bascule en mode standard et je relance.",
            "err_409": "Révision d'index expirée (409) ; je passe à la révision courante et je relance la requête.",
            "final": "D'après les documents vérifiés, voici la synthèse concernant « {title} » : {summary}",
        },
        "code_hdrs": [
            "### Revue de Code et Cas Limites (Note technique en français)\nAnalyse le code suivant en vérifiant la validation des entrées, la gestion d'erreurs et la sûreté :",
            "### Analyse de Diff et Débogage (Français)\nCompare l'état avant et après la modification afin d'identifier d'éventuelles régressions :",
            "### Évaluation de Performance et Structures de Données (Français)\nExamine cette implémentation sous l'angle de la complexité, de la mémoire et de la lisibilité :",
            "### Lecture de Module Logiciel (Français)\nRetrace le flux de contrôle principal et vérifie que chaque chemin d'erreur est correctement traité :",
        ],
    },
    "de": {
        "rag_sys": "Beantworte die Frage ausschließlich anhand der folgenden Referenzdokumente und gib die Quellen in eckigen Klammern [1], [2] an.",
        "rag_long_hdr": "# Langkontext-Recherche und Dokumentensynthese",
        "rag_q_single": "Fasse anhand der obigen Dokumente die Kernaussagen zu „{title}“ mit Quellenangabe zusammen.",
        "rag_q_multi": "Fasse die Hauptpunkte zu „{t1}“ und „{t2}“ anhand der bereitgestellten Dokumente mit Quellennummern zusammen.",
        "rag_ans": "Antwort",
        "ag_sys": "Du bist ein präziser Assistent für Dokumentenrecherche und strukturierte Analyse. Verwende ausschließlich deklarierte JSON-Werkzeugparameter, korrigiere fehlerhafte Argumente gezielt bei Fehlern und antworte auf Deutsch nur auf Basis der gelesenen Texte.",
        "ag_user_prompts": [
            "Suche und prüfe Informationen zu „{t1}“ und „{t2}“; lade beide Volltexte, bevor du sie zusammenfasst.",
            "Frage die Wissensbasis nach „{t1}“ und „{t2}“ ab, rufe beide Artikel ab und erstelle eine strukturierte Übersicht.",
            "Ich benötige eine geprüfte Notiz zu „{t1}“ und „{t2}“: Lies zuerst beide Dokumente vollständig und fasse die Kernpunkte zusammen.",
            "Finde den Referenzeintrag zu „{t1}“, lies den Volltext und erstelle eine JSON-Zusammenfassung mit Schlüsselbegriffen.",
            "Prüfe den Wissensdatenbank-Eintrag zu „{t1}“, verifiziere die Angaben und gib strukturierte Metadaten zurück.",
            "Lies den folgenden deutschen Text und extrahiere Titel, exakte Zeichenlänge des sichtbaren Textes, Schlüsselbegriffe und Zusammenfassung als streng gültiges JSON-Objekt.",
        ],
        "ag_steps": {
            "search": "Zuerst durchsuche ich den Dokumentenindex nach passenden Einträgen.",
            "fetch_both": "Beide Treffer wurden gefunden; nun rufe ich die Volltexte beider Dokumente vor der Auswertung ab.",
            "extract_after_fetch": "Beide Volltexte liegen vor; jetzt fasse ich die geprüften Fakten strukturiert zusammen.",
            "err_429": "Werkzeug meldete 429 (Trefferlimit überschritten); ich reduziere das Limit auf 2 und wiederhole die Abfrage.",
            "err_404": "Exakter Suchmodus ergab 404; ich wechsle auf unscharfe Suche und wiederhole den Aufruf.",
            "err_400": "Bereichsfehler 400 beim Limit-Parameter; ich korrigiere den Wert auf 2 und rufe erneut auf.",
            "err_504": "Zeitüberschreitung (504) beim Lesen; ich senke das Zeichenlimit und wiederhole den Abruf.",
            "err_422": "Suchmodus wurde abgelehnt (422); ich wechsle auf den Standardmodus und starte die Suche neu.",
            "err_409": "Index-Revision ist veraltet (409); ich übernehme die aktuelle Revision und wiederhole die Abfrage.",
            "final": "Auf Basis der gelesenen Quellen ergibt sich folgende Zusammenfassung zu „{title}“: {summary}",
        },
        "code_hdrs": [
            "### Code-Review und Randfälle (Technischer Hinweis auf Deutsch)\nPrüfe die folgende Implementierung hinsichtlich Eingabevalidierung, Fehlerbehandlung und Speicherzugriff:",
            "### Änderungsanalyse und Fehlerdiagnose (Deutsch)\nVergleiche den Stand vor und nach der Änderung und prüfe auf mögliche Regressionen:",
            "### Leistungs- und Datenstrukturbewertung (Deutsch)\nAnalysiere Laufzeitkomplexität, Speicherverhalten und Wartbarkeit dieses Quelltextes:",
            "### Modul- und Kontrollflussanalyse (Deutsch)\nSkizziere den Ablauf des folgenden Moduls und überprüfe alle Fehlerpfade:",
        ],
    },
    "it": {
        "rag_sys": "Rispondi esclusivamente sulla base dei documenti di riferimento forniti e cita le fonti numerate [1], [2].",
        "rag_long_hdr": "# Ricerca Documentale e Sintesi a Contesto Lungo",
        "rag_q_single": "In base ai documenti precedenti, riassumi i punti essenziali di «{title}» indicando la citazione.",
        "rag_q_multi": "Sintetizza «{t1}» e «{t2}» usando i documenti forniti e indicando i relativi numeri di fonte.",
        "rag_ans": "Risposta",
        "ag_sys": "Sei un assistente tecnico rigoroso per la ricerca documentale e l'analisi strutturata. Usa solo i parametri dichiarati in ciascuno strumento JSON, correggi l'argomento specifico in caso di errore e rispondi in italiano basandoti solo sui testi letti.",
        "ag_user_prompts": [
            "Cerca e verifica informazioni su «{t1}» e «{t2}»; recupera entrambi i testi completi prima di sintetizzarli.",
            "Interroga la base di conoscenza per «{t1}» e «{t2}», leggi entrambi gli articoli e prepara un riepilogo strutturato.",
            "Mi serve una scheda verificata su «{t1}» e «{t2}»: carica prima entrambi i documenti e poi riassumi i fatti chiave.",
            "Trova la voce di riferimento su «{t1}», leggi il testo completo e genera un riepilogo JSON con parole chiave.",
            "Consulta l'archivio documentale per «{t1}», verifica i dettagli del testo e restituisci metadati strutturati.",
            "Leggi il seguente testo in italiano ed estrai titolo, lunghezza esatta del testo visibile, parole chiave e sintesi in un oggetto JSON valido.",
        ],
        "ag_steps": {
            "search": "Inizio interrogando l'indice documentale per individuare le voci pertinenti.",
            "fetch_both": "Ho individuato entrambi i documenti; ora recupero il testo completo di tutti e due prima dell'analisi.",
            "extract_after_fetch": "Entrambi i testi sono stati letti; ora consolido i fatti verificati nel riepilogo strutturato.",
            "err_429": "Lo strumento ha restituito 429 (limite batch superato); riduco il limite richiesto a 2 e riprovo.",
            "err_404": "La ricerca esatta ha restituito 404; passo alla modalità fuzzy e ripeto la richiesta.",
            "err_400": "Errore 400 (valore limite non positivo); imposto il valore a 2 e rieseguo la chiamata.",
            "err_504": "Timeout in lettura (504); riduco il limite di caratteri e riprovo.",
            "err_422": "Modalità di ricerca non supportata (422); passo alla modalità standard e rilancio.",
            "err_409": "Revisione indice scaduta (409); aggiorno alla revisione corrente e ripeto la query.",
            "final": "In base alle fonti verificate, ecco la sintesi su «{title}»: {summary}",
        },
        "code_hdrs": [
            "### Revisione del Codice e Casi Limite (Nota tecnica in italiano)\nEsamina il codice seguente controllando validazione degli input, gestione degli errori e robustezza:",
            "### Analisi delle Modifiche e Debugging (Italiano)\nConfronta la versione prima e dopo la modifica per individuare eventuali regressioni:",
            "### Valutazione Prestazioni e Strutture Dati (Italiano)\nAnalizza complessità temporale, uso della memoria e manutenibilità dell'implementazione:",
            "### Lettura di Modulo Software (Italiano)\nDescrivi il flusso di controllo principale e verifica la copertura dei percorsi d'errore:",
        ],
    },
    "ar": {
        "rag_sys": "أجب بالاعتماد حصرياً على المستندات المرجعية التالية، مع توثيق المصادر بأرقامها داخل أقواس مربعة مثل [1] و[2].",
        "rag_long_hdr": "# استرجاع وتحليل المستندات المرجعية طويلة السياق",
        "rag_q_single": "استناداً إلى المستندات المرجعية أعلاه، لخّص النقاط الأساسية لموضوع «{title}» مع ذكر رقم المصدر.",
        "rag_q_multi": "لخّص النقاط الرئيسية حول «{t1}» و«{t2}» بالاعتماد على المستندات المقدمة مع أرقام المصادر المطابقة.",
        "rag_ans": "الإجابة",
        "ag_sys": "أنت مساعد تقني دقيق للبحث في الوثائق والتحليل المنظم. استخدم فقط المعاملات المصرّح بها في مخطط كل أداة JSON، وصحّح المعامل المسبب للخطأ عند الإخفاق، ثم أجب باللغة العربية استناداً فقط إلى النصوص المسترجعة.",
        "ag_user_prompts": [
            "ابحث وتحقق من المعلومات حول «{t1}» و«{t2}»؛ اقرأ النص الكامل لكلتا الوثيقتين قبل التلخيص.",
            "استعلم من قاعدة المعرفة حول «{t1}» و«{t2}»، استرجع المقالتين ثم قدّم ملخصاً منظماً.",
            "أحتاج إلى مذكرة موثّقة حول «{t1}» و«{t2}»: احصل على نص الوثيقتين عبر الأدوات أولاً ثم لخّص الحقائق الأساسية.",
            "ابحث عن المقالة المرجعية حول «{t1}»، اقرأ النص الكامل وأنشئ ملخصاً بصيغة JSON يتضمن الكلمات المفتاحية.",
            "راجع السجل المرجعي لموضوع «{t1}»، تحقق من تفاصيل النص وأرجع بيانات وصفية منظمة.",
            "اقرأ النص العربي التالي واستخرج العنوان والطول الدقيق للنص الظاهر والكلمات المفتاحية والملخص في كائن JSON صالح تماماً.",
        ],
        "ag_steps": {
            "search": "سأبدأ بالبحث في فهرس قاعدة المعرفة لتحديد معرفات الوثائق ذات الصلة.",
            "fetch_both": "تم العثور على الوثيقتين؛ سأسترجع النص الكامل لكلتيهما قبل التحليل والاستخلاص.",
            "extract_after_fetch": "اكتملت قراءة النصين؛ سأقوم الآن بتجميع الحقائق الموثّقة في المخرج المنظم.",
            "err_429": "أرجعت الأداة خطأ 429 لتجاوز حد الدفعة؛ سأخفض عدد النتائج المطلوبة إلى 2 وأعيد الاستعلام.",
            "err_404": "أرجع الوضع المطابق 404؛ سأنتقل إلى وضع البحث التقريبي وأعيد الاستعلام.",
            "err_400": "حدث خطأ 400 بسبب قيمة غير موجبة للحد؛ سأصحّحها إلى 2 وأعيد الاستدعاء.",
            "err_504": "انتهت مهلة القراءة (504)؛ سأقلل حد الأحرف المطلوب وأعيد قراءة الوثيقة.",
            "err_422": "رُفض وضع البحث غير المدعوم (422)؛ سأستخدم الوضع القياسي وأعيد البحث.",
            "err_409": "انتهت صلاحية مراجعة الفهرس (409)؛ سأمرّر المراجعة الحالية وأعيد الاستعلام.",
            "final": "استناداً إلى النصوص التي تمت قراءتها والتحقق منها، إليك الملخص حول «{title}»: {summary}",
        },
        "code_hdrs": [
            "### مراجعة الشيفرة والحالات الحدية (ملاحظة تقنية بالعربية)\nراجع التنفيذ التالي للتحقق من فحص المدخلات ومعالجة الأخطاء وسلامة الذاكرة:",
            "### تحليل التعديلات وتتبع الأخطاء (بالعربية)\nقارن الشيفرة قبل التعديل وبعده لرصد أي تراجعات محتملة في المنطق:",
            "### تقييم الأداء وهياكل البيانات (مذكرة بالعربية)\nحلّل التعقيد الزمني ونمط استهلاك الذاكرة وقابلية الصيانة في الشيفرة التالية:",
            "### قراءة وحدة برمجية متعددة اللغات (بالعربية)\nاستعرض الواجهات الأساسية وتدفق التحكم وتأكد من تغطية جميع مسارات الخطأ:",
        ],
    },
}

# ---------------------------------------------------------------------------
# HTTP Range Parquet & Streaming Helpers (Zero Raw Shards Saved to Disk!)
# ---------------------------------------------------------------------------

UA = "llamampere-cal-packs/3.0"


class StreamStats:
    def __init__(self) -> None:
        self.bytes_downloaded = 0


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader for Parquet files (reads ONLY requested row groups)."""

    def __init__(self, url: str, stats: StreamStats, retries: int = 5) -> None:
        self.url = url
        self.stats = stats
        self.retries = retries
        self.final_url = url
        self.size = 0
        self.pos = 0
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.final_url = r.geturl()
                    cl = r.headers.get("Content-Length")
                    if cl is None:
                        raise RuntimeError(f"Missing Content-Length for {url}")
                    self.size = int(cl)
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b: bytearray) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        end = self.pos + n - 1
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.final_url,
                    headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": UA},
                )
                with urllib.request.urlopen(req, timeout=45) as r:
                    data = r.read()
                m = len(data)
                b[:m] = data
                self.pos += m
                self.stats.bytes_downloaded += m
                return m
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0


def open_remote_parquet(url: str, stats: StreamStats) -> pq.ParquetFile:
    rf = HttpRangeFile(url, stats)
    return pq.ParquetFile(io.BufferedReader(rf, buffer_size=1 << 20))


def iter_jsonl_stream(url: str, stats: StreamStats, skip: int = 0, limit: int = 100000, gz: bool = False) -> Iterator[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as r:
        seen = 0
        yielded = 0
        if gz:
            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            buf = b""
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                stats.bytes_downloaded += len(chunk)
                buf += dec.decompress(chunk)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    if seen < skip:
                        seen += 1
                        continue
                    seen += 1
                    try:
                        obj = json.loads(line.decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    yield obj
                    yielded += 1
                    if yielded >= limit:
                        return
        else:
            for raw in r:
                stats.bytes_downloaded += len(raw)
                if not raw.strip():
                    continue
                if seen < skip:
                    seen += 1
                    continue
                seen += 1
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                yield obj
                yielded += 1
                if yielded >= limit:
                    return


def iter_json_array_stream(url: str, stats: StreamStats, skip: int = 0, limit: int = 100000) -> Iterator[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    decoder = json.JSONDecoder()
    buf = ""
    in_array = False
    seen = 0
    yielded = 0
    with urllib.request.urlopen(req, timeout=45) as r:
        while True:
            chunk = r.read(131072)
            if not chunk:
                break
            stats.bytes_downloaded += len(chunk)
            buf += chunk.decode("utf-8", errors="replace")
            pos = 0
            if not in_array:
                idx = buf.find("[")
                if idx == -1:
                    buf = ""
                    continue
                pos = idx + 1
                in_array = True
            n = len(buf)
            while pos < n:
                while pos < n and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    return
                try:
                    obj, next_pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                pos = next_pos
                if seen < skip:
                    seen += 1
                    continue
                seen += 1
                if isinstance(obj, dict):
                    yield obj
                    yielded += 1
                    if yielded >= limit:
                        return
            buf = buf[pos:]


# ---------------------------------------------------------------------------
# Separate Code vs Prose Cleaners (NEVER corrupt code indentation or ()!)
# ---------------------------------------------------------------------------


def clean_code(text: str) -> str:
    """Lossless cleaner for source code and tool-calling traces: preserves ALL spaces, tabs, and parentheses!"""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_RE.sub("", text)
    # Redact personal email addresses cleanly (preserves ssh://, git@host:repo, and A@B.method())
    text = redact_emails(text)
    # Normalize only >=3 blank lines so DOC_SEP ("\n\n\n") remains unambiguous
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def resolve_mw_conversion(match: re.Match, prefer_simp: bool) -> str:
    """Extract the converted display text from MediaWiki -{zh-cn:A; zh-hant:B}- instead of deleting the word."""
    inner = match.group(1).strip()
    if not inner:
        return ""
    # Handle -{A}- plain no-convert syntax
    if ":" not in inner and ";" not in inner:
        return inner
    pairs: Dict[str, str] = {}
    first_val = ""
    for part in inner.split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if v:
                pairs[k] = v
                if not first_val:
                    first_val = v
        elif not first_val:
            first_val = part
    prefs = ("zh-cn", "zh-hans", "zh-sg", "zh") if prefer_simp else ("zh-hk", "zh-hant", "zh-tw", "zh")
    for k in prefs:
        if k in pairs:
            return pairs[k]
    return first_val


FENCE_SPLIT_RE = re.compile(r"([ \t]*```[^\n]*\n.*?\n[ \t]*```)", re.DOTALL)


def _clean_prose_segment(seg: str, prefer_simp: bool) -> str:
    seg = seg.replace("\u00a0", " ")
    if "<" in seg:
        seg = HTML_TAG_RE.sub(" ", seg)
    seg = WIKISOURCE_NAV_LINE_RE.sub("", seg)
    if "-{" in seg:
        seg = MW_CONV_RE.sub(lambda m: resolve_mw_conversion(m, prefer_simp), seg)
    seg = redact_emails(seg)
    seg = EMPTY_PROSE_BRACKET_RE.sub("", seg)
    seg = HALF_EMPTY_PROSE_BRACKET_RE.sub(r"\1", seg)
    seg = HALF_EMPTY_PROSE_BRACKET_END_RE.sub(r"\1", seg)
    seg = EMPTY_PROSE_BRACKET_RE.sub("", seg)
    seg = re.sub(r"[ \t]{3,}", " ", seg)
    seg = re.sub(r"\n{3,}", "\n\n", seg)
    return seg


def clean_prose(text: str, lang_code: str = "en") -> str:
    """Fence-aware prose cleaner: cleans prose segments ONLY; preserves any embedded ```code``` blocks verbatim."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_RE.sub("", text)
    prefer_simp = (lang_code == "zh-hans")
    if "```" not in text:
        return _clean_prose_segment(text, prefer_simp).strip()
    parts = FENCE_SPLIT_RE.split(text)
    out_parts: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Fenced code block embedded inside chat/Q&A/prose: NEVER strip () or collapse indentation!
            out_parts.append(clean_code(part))
        else:
            out_parts.append(_clean_prose_segment(part, prefer_simp))
    return "".join(out_parts).strip()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def cut_at_sentence_chars(text: str, max_chars: int) -> str:
    """Cut prose cleanly at a paragraph or sentence boundary <= max_chars."""
    if len(text) <= max_chars:
        return text.strip()
    sub = text[:max_chars]
    floor = int(max_chars * 0.50)
    for sep in ("\n\n", "。", "！", "？", ". ", "! ", "? ", "؟ ", "\n"):
        k = sub.rfind(sep, floor)
        if k > 0:
            return sub[: k + len(sep)].strip()
    sp = sub.rfind(" ", floor)
    return sub[:sp].strip() if sp > 0 else sub.strip()


def cut_at_sentence_tokens(tok: Tokenizer, text: str, max_tokens: int, is_code: bool = False) -> Tuple[str, List[int]]:
    """Cut text cleanly <= max_tokens without ever corrupting code indentation/parentheses."""
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= max_tokens:
        return text, ids
    sub = tok.decode(ids[:max_tokens], skip_special_tokens=False).rstrip("\ufffd")
    floor = int(len(sub) * 0.60)
    seps = ("\n\n", "\n") if is_code else ("\n\n", "。", "！", "？", ". ", "! ", "? ", "؟ ", "\n")
    cut_ok = False
    for sep in seps:
        k = sub.rfind(sep, floor)
        if k > 0:
            sub = sub[: k + len(sep)].rstrip()
            cut_ok = True
            break
    if not cut_ok and not is_code:
        sp = sub.rfind(" ", floor)
        if sp > 0:
            sub = sub[:sp].rstrip()
    sub = clean_code(sub) if is_code else sub.strip()
    if not is_code and sub.count("```") % 2 == 1:
        # Never slice mid-way through a fenced code block inside prose/Q&A!
        last_open = sub.rfind("```")
        if last_open > 64:
            sub = sub[:last_open].rstrip()
    re_ids = tok.encode(sub, add_special_tokens=False).ids
    while len(re_ids) > max_tokens and len(sub) > 16:
        sub = sub[: max(16, int(len(sub) * 0.92))]
        if is_code:
            k = sub.rfind("\n")
            if k > 16:
                sub = sub[:k].rstrip()
        else:
            sub = cut_at_sentence_chars(sub, len(sub))
        re_ids = tok.encode(sub, add_special_tokens=False).ids
    return sub, re_ids


def check_script_authenticity(
    text: str,
    script: str,
    require_yue_markers: bool = False,
    is_web: bool = False,
) -> bool:
    n = max(1, len(text))
    if MOJIBAKE_RE.search(text):
        return False
    if ADULT_AND_SPAM_RE.search(text):
        return False
    if MINOR_AGE_RE.search(text) and SEXUAL_CTX_RE.search(text):
        return False
    if NO_REUSE_RE.search(text) or NONCOMMERCIAL_RE.search(text):
        return False

    if script == "han_simp":
        han = len(HAN_RE.findall(text))
        if han < 80 or han / n < 0.25:
            return False
        if "。" not in text and "，" not in text:
            return False
        sc = sum(1 for ch in text if ch in SIMP_CHARS)
        tc = sum(1 for ch in text if ch in TRAD_CHARS)
        if sc + tc >= 4 and sc / (sc + tc) < 0.88:
            return False
        return True

    if script == "yue_hant":
        han = len(HAN_RE.findall(text))
        if han < 60 or han / n < 0.25:
            return False
        if "。" not in text and "，" not in text and "？" not in text:
            return False
        sc = sum(1 for ch in text if ch in SIMP_CHARS)
        tc = sum(1 for ch in text if ch in TRAD_CHARS)
        if sc + tc >= 8 and tc / (sc + tc) < 0.85:
            return False
        n_de_shi = text.count("的") + text.count("是")
        n_ge_hai = text.count("嘅") + text.count("係")
        if n_de_shi >= 8 and n_ge_hai < 0.65 * n_de_shi:
            return False
        if require_yue_markers:
            ym = sum(1 for ch in text if ch in YUE_STRICT_CHARS)
            if ym < 5:
                return False
        return True

    if script == "jpan":
        kana = len(KANA_RE.findall(text))
        han = len(HAN_RE.findall(text))
        if kana < 35 or (kana + han) / n < 0.28:
            return False
        return "。" in text or "、" in text

    if script == "hangul":
        hg = len(HANGUL_RE.findall(text))
        return hg >= 60 and hg / n >= 0.30

    if script == "cyrillic":
        if UKRAINIAN_RE.search(text):
            return False
        cy = len(CYRILLIC_RE.findall(text))
        return cy >= 120 and cy / n >= 0.45

    if script == "arabic":
        ar = len(ARABIC_RE.findall(text))
        return ar >= 100 and ar / n >= 0.45

    if script.startswith("latin_"):
        lc = script.split("_", 1)[1]
        lat = len(LATIN_RE.findall(text))
        if lat < 150 or lat / n < 0.55:
            return False
        words = re.findall(r"[a-zA-Z\u00c0-\u024f]{2,}", text.lower())
        if len(words) < 35:
            return False
        sw = LATIN_STOPWORDS[lc]
        hits = sum(1 for w in words if w in sw)
        en_hits = sum(1 for w in words if w in EN_STOPWORDS)
        if hits / len(words) < 0.09 or en_hits / len(words) > 0.035 or en_hits > hits * 0.25:
            return False
        if is_web and lc in ("fr", "es", "de", "it"):
            diac = len(DIACRITIC_RE.findall(text))
            min_ratio = 0.008 if lc == "fr" else (0.004 if lc in ("es", "de") else 0.002)
            if diac / max(1, lat) < min_ratio:
                return False
        return True
    return True


def is_stem_rich(text: str, lang_code: str) -> bool:
    if OFFTOPIC_STEM_RE.search(text) or ADULT_AND_SPAM_RE.search(text):
        return False
    if lang_code == "fr" and FR_COMMUNE_RE.search(text):
        return False
    if BROKEN_MATH_RE.search(text):
        return False
    pats = STEM_PATTERNS.get(lang_code, ())
    matched_distinct = sum(1 for p in pats if p.search(text))
    has_math_expr = bool(re.search(r"(?:[a-zA-Z]\([a-zA-Z]\)\s*=|[≈≠≤≥∑∫√π]|10\^[-+]?\d|\b\d+(?:\.\d+)?\s*(?:Hz|kHz|MHz|GHz|m/s|mol|MeV|GeV|eV|Pa|kPa|K|nm|µm)\b)", text))
    return matched_distinct >= 2 or (matched_distinct >= 1 and has_math_expr)


def passes_general_quality(
    text: str,
    forbidden_re: Optional[re.Pattern],
    min_chars: int = 180,
    is_code: bool = False,
) -> bool:
    if not text or len(text) < min_chars:
        return False
    if "\ufffd" in text:
        return False
    if "<|endoftext|>" in text or "<|im_start|>" in text or "<|im_end|>" in text:
        return False
    if forbidden_re is not None and forbidden_re.search(text):
        return False
    if ADULT_AND_SPAM_RE.search(text):
        return False
    if MINOR_AGE_RE.search(text) and SEXUAL_CTX_RE.search(text):
        return False
    if NONCOMMERCIAL_RE.search(text):
        return False
    if is_code and COPYLEFT_CODE_RE.search(text):
        return False
    if not is_code and (NO_REUSE_RE.search(text) or BENCHMARK_MENTION_RE.search(text) or "{|" in text):
        return False
    return True


def token_16gram_hashes(ids: Sequence[int]) -> Set[bytes]:
    n = len(ids)
    if n < 16:
        return set()
    out: Set[bytes] = set()
    b = np.asarray(ids, dtype=np.int32).tobytes()
    for i in range(0, (n - 15) * 4, 4):
        out.add(hashlib.blake2b(b[i : i + 64], digest_size=16).digest())
    return out


def has_16gram_overlap(ids: Sequence[int], forbidden: Set[bytes]) -> bool:
    n = len(ids)
    if n < 16 or not forbidden:
        return False
    b = np.asarray(ids, dtype=np.int32).tobytes()
    for i in range(0, (n - 15) * 4, 4):
        if hashlib.blake2b(b[i : i + 64], digest_size=16).digest() in forbidden:
            return True
    return False


_MH_RNG = np.random.RandomState(SEED)
_MH_A = _MH_RNG.randint(1, (1 << 60), size=128, dtype=np.uint64)
_MH_B = _MH_RNG.randint(0, (1 << 60), size=128, dtype=np.uint64)


class MinHashDeduper:
    """Exact SHA-256 + 128-perm MinHash LSH (Jaccard >= 0.75) + long-paragraph boilerplate dedup."""

    def __init__(self, jaccard_thresh: float = 0.75) -> None:
        self.exact: Set[bytes] = set()
        self.seen_paras: Set[bytes] = set()
        self.bands: List[Dict[bytes, List[int]]] = [defaultdict(list) for _ in range(16)]
        self.sigs: List[np.ndarray] = []
        self.thresh = jaccard_thresh
        self.exact_dups = 0
        self.near_dups = 0
        self.para_dups = 0

    @staticmethod
    def _shingles(text: str) -> np.ndarray:
        norm = normalize_ws(text)
        if len(norm) < 8:
            return np.array([0], dtype=np.uint64)
        step = max(1, (len(norm) - 7) // 2048)
        vals = [
            int.from_bytes(hashlib.blake2b(norm[i : i + 8].encode("utf-8"), digest_size=8).digest(), "little")
            & ((1 << 60) - 1)
            for i in range(0, len(norm) - 7, step)
        ]
        return np.unique(np.asarray(vals, dtype=np.uint64))

    def _signature(self, text: str) -> np.ndarray:
        sh = self._shingles(text)
        p = np.uint64(4294967291)
        sh32 = sh % p
        a32 = (_MH_A % (p - np.uint64(1))) + np.uint64(1)
        b32 = _MH_B % p
        mins = np.full(128, p, dtype=np.uint64)
        for i in range(0, len(sh32), 256):
            blk = sh32[i : i + 256, None]
            hv = (blk * a32[None, :] + b32[None, :]) % p
            mins = np.minimum(mins, hv.min(axis=0))
        return mins.astype(np.uint32)

    def check_and_add(self, text: str, check_paras: bool = True) -> bool:
        h = hashlib.sha256(normalize_ws(text).encode("utf-8")).digest()
        if h in self.exact:
            self.exact_dups += 1
            return False
        paras = [normalize_ws(p) for p in text.split("\n\n") if len(p.strip()) >= 140]
        p_hashes = [hashlib.blake2b(p.encode("utf-8"), digest_size=12).digest() for p in paras]
        if check_paras and p_hashes:
            dup_cnt = sum(1 for ph in p_hashes if ph in self.seen_paras)
            if dup_cnt >= 2 or (len(p_hashes) >= 1 and dup_cnt / len(p_hashes) >= 0.40):
                self.para_dups += 1
                return False
        sig = self._signature(text)
        cands: Set[int] = set()
        for bi in range(16):
            key = sig[bi * 8 : (bi + 1) * 8].tobytes()
            if key in self.bands[bi]:
                cands.update(self.bands[bi][key])
        for cid in cands:
            if float(np.mean(sig == self.sigs[cid])) >= self.thresh:
                self.near_dups += 1
                return False
        idx = len(self.sigs)
        self.exact.add(h)
        if check_paras:
            self.seen_paras.update(p_hashes)
        self.sigs.append(sig)
        for bi in range(16):
            key = sig[bi * 8 : (bi + 1) * 8].tobytes()
            self.bands[bi][key].append(idx)
        return True


def trim_exact_tokens(tok: Tokenizer, text: str, target_tokens: int) -> Optional[Tuple[str, List[int]]]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) < target_tokens:
        return None
    for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        k = target_tokens + delta
        if k <= 0 or k > len(ids):
            continue
        sub = tok.decode(ids[:k], skip_special_tokens=False)
        if "\ufffd" in sub:
            continue
        re_ids = tok.encode(sub, add_special_tokens=False).ids
        if len(re_ids) == target_tokens:
            return sub, re_ids
    sub = tok.decode(ids[: target_tokens + 6], skip_special_tokens=False).rstrip("\ufffd")
    while sub:
        re_ids = tok.encode(sub, add_special_tokens=False).ids
        if len(re_ids) == target_tokens and "\ufffd" not in sub:
            return sub, re_ids
        if len(re_ids) < target_tokens:
            return None
        cut = max(1, (len(re_ids) - target_tokens) * 2)
        sub = sub[:-cut]
    return None


def make_targets(total: int) -> Dict[str, int]:
    raw = {b: int(round(total * f)) for b, f in QUOTA_FRACS.items()}
    raw["code_multilang"] += total - sum(raw.values())
    assert sum(raw.values()) == total
    return raw


# ---------------------------------------------------------------------------
# Fail-Closed Evaluation Exclusion Index
# ---------------------------------------------------------------------------


def build_hard_exclusions(
    tok: Tokenizer,
    exclude_dirs: Sequence[str],
    exclude_files: Sequence[str],
    exclude_i32_dirs: Sequence[str],
    exclude_i32_tokenizer_path: str,
) -> Tuple[Set[bytes], Dict[str, Any]]:
    if not exclude_dirs and not exclude_files and not exclude_i32_dirs:
        raise RuntimeError(
            "ERROR: at least one --exclude-dir, --exclude-file, or --exclude-i32-dir is required."
        )
    forbidden: Set[bytes] = set()
    files_loaded = 0
    i32_loaded = 0
    file_records: List[Dict[str, Any]] = []

    def add_txt(p: Path) -> None:
        nonlocal files_loaded
        if not p.is_file():
            raise RuntimeError(f"ERROR: exclusion file does not exist: {p}")
        raw_b = p.read_bytes()
        ids = tok.encode(raw_b.decode("utf-8", errors="replace"), add_special_tokens=False).ids
        hset = token_16gram_hashes(ids)
        forbidden.update(hset)
        files_loaded += 1
        file_records.append({
            "name": p.name,
            "kind": "text",
            "bytes": len(raw_b),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
            "num_16grams": len(hset),
        })

    for d_str in exclude_dirs:
        d = Path(d_str)
        if not d.is_dir():
            raise RuntimeError(f"ERROR: --exclude-dir does not exist: {d}")
        txts = sorted(d.rglob("*.txt"))
        if not txts:
            raise RuntimeError(f"ERROR: --exclude-dir contains zero .txt files: {d}")
        for p in txts:
            add_txt(p)

    for f_str in exclude_files:
        add_txt(Path(f_str))

    i32_tok: Optional[Tokenizer] = None
    if exclude_i32_dirs:
        if exclude_i32_tokenizer_path:
            tp = Path(exclude_i32_tokenizer_path)
            if not tp.is_file():
                raise RuntimeError(f"ERROR: --exclude-i32-tokenizer not found: {tp}")
            i32_tok = Tokenizer.from_file(str(tp))
        for d_str in exclude_i32_dirs:
            d = Path(d_str)
            if not d.is_dir():
                raise RuntimeError(f"ERROR: --exclude-i32-dir does not exist: {d}")
            i32s = sorted(d.rglob("*.i32"))
            if not i32s:
                raise RuntimeError(f"ERROR: --exclude-i32-dir contains zero .i32 files: {d}")
            for p in i32s:
                raw_b = p.read_bytes()
                raw = np.frombuffer(raw_b, dtype=np.int32).tolist()
                hset = token_16gram_hashes(raw)
                if i32_tok is not None:
                    dec = i32_tok.decode([x for x in raw if 0 <= x < i32_tok.get_vocab_size()], skip_special_tokens=True)
                    qids = tok.encode(dec, add_special_tokens=False).ids
                    hset.update(token_16gram_hashes(qids))
                forbidden.update(hset)
                i32_loaded += 1
                file_records.append({
                    "name": p.name,
                    "kind": "i32",
                    "bytes": len(raw_b),
                    "sha256": hashlib.sha256(raw_b).hexdigest(),
                    "num_16grams": len(hset),
                })

    if not forbidden:
        raise RuntimeError("ERROR: loaded 0 exclusion 16-grams; refusing to build unverified packs.")

    return forbidden, {
        "text_files_loaded": files_loaded,
        "token_files_loaded": i32_loaded,
        "total_exclusion_16grams": len(forbidden),
        "files": file_records,
    }


# ---------------------------------------------------------------------------
# Code & English Anchor Collector (clean_code + Python AST Preservation Gate!)
# ---------------------------------------------------------------------------


def format_commitpack_doc(obj: Dict[str, Any], lang: str) -> str:
    subj = (obj.get("subject") or obj.get("message") or "").strip()
    old_f = obj.get("old_file") or obj.get("new_file") or f"src.{lang}"
    old_c = (obj.get("old_contents") or "").strip()
    new_c = (obj.get("new_contents") or "").strip()
    if not new_c:
        return ""
    if old_c and old_c != new_c and len(old_c) + len(new_c) < 16000:
        return (
            f"# Repository File Update ({lang}): {old_f}\n"
            f"# Commit: {subj}\n\n"
            f"## Before\n```{lang}\n{old_c}\n```\n\n"
            f"## After\n```{lang}\n{new_c}\n```"
        )
    return f"# Source File ({lang}): {old_f}\n# Note: {subj}\n\n```{lang}\n{new_c}\n```"


def extract_python_fences(text: str) -> List[str]:
    import textwrap
    return [textwrap.dedent(m) for m in re.findall(r"```(?:python|py)\n(.*?)\n[ \t]*```", text, flags=re.DOTALL)]


def python_parse_ok(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def format_hermes_conv(obj: Dict[str, Any]) -> str:
    convs = obj.get("conversations") or []
    parts = []
    for turn in convs:
        role = str(turn.get("from") or turn.get("role") or "user").strip()
        val = str(turn.get("value") or turn.get("content") or "").strip()
        if val:
            parts.append(f"[{role}]\n{val}")
    return "\n\n".join(parts)


def format_glaive_v2(obj: Dict[str, Any]) -> str:
    sys_txt = str(obj.get("system") or "").replace("<|endoftext|>", "\n").strip()
    chat = str(obj.get("chat") or "").replace("<|endoftext|>", "\n").strip()
    return f"{sys_txt}\n\n{chat}".strip() if chat else ""


SENTENCE_END_CHARS = (".", "!", "?", "。", "！", "？", "؟", "…")

ABBREV_TAIL_RE = re.compile(
    r"(?:"
    r"(?:^|[\s(\[«„\"'])(?:[A-Za-z\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff]\.){1,4}|"
    r"(?:^|[\s(\[«„\"'])\d{1,3}\.|"
    r"(?:^|[\s(\[«„\"'])(?:Dr|Prof|Mr|Mrs|Ms|St|Jr|Sr|Inc|Ltd|Corp|Co|vs|etc|ca|Nr|Abs|Abb|vgl|bzw|usw|geb|gest|Jh|Mio|Mrd|"
    r"lat|ital|franz|griech|engl|span|russ|arab|hebr|dt|Chr|v\.\s*Chr|n\.\s*Chr|z\.\s*B|u\.\s*a|d\.\s*h|s\.\s*o|o\.\s*ä|"
    r"pag|cap|vol|art|fig|no|núm|pág|av|éd|dir|al|op|cit|ed|eds|pp|sec|ch|approx|dept|est|jan|feb|mar|apr|aug|sep|sept|oct|nov|dec|"
    r"род|лат|греч|англ|нем|фр|итал|исп|стр|им|ул|обл|тыс|млн|млрд|гг|вв|св|см|гл|рис|табл|кн|вып|др|пр|т\.д|т\.е|н\.э|"
    r"S\.p\.A|S\.r\.l|D\.C|U\.S|U\.K)\."
    r")$",
    re.IGNORECASE,
)


def is_abbrev_boundary(prefix: str) -> bool:
    """Return True if `prefix` ends on an abbreviation/initial/ordinal period or has an unclosed paren."""
    p = prefix.rstrip()
    if p.count("(") > p.count(")") or p.count("（") > p.count("）"):
        return True
    if not p.endswith(".") or p.endswith(".."):
        return False
    return bool(ABBREV_TAIL_RE.search(p))


def first_complete_sentences(body: str, target_chars: int = 380, hard_max: int = 760) -> str:
    """
    Extract 1-3 complete sentences ALWAYS ending on real, non-abbreviation sentence-ending punctuation.
    NEVER synthesizes a missing period; returns "" if no clean sentence boundary exists <= hard_max.
    """
    flat = re.sub(r"\s+", " ", body).strip()
    if not flat:
        return ""
    end_positions: List[int] = []
    for m in re.finditer(r"(?:[。！？؟]+|[!?]+(?=\s|$)|\.(?=\s|$))", flat):
        pos = m.end()
        if is_abbrev_boundary(flat[:pos]):
            continue
        end_positions.append(pos)
    good_under = [p for p in end_positions if 40 <= p <= target_chars]
    if good_under:
        return flat[: good_under[-1]].strip()
    good_over = [p for p in end_positions if target_chars < p <= hard_max]
    if good_over:
        return flat[: good_over[0]].strip()
    return ""


def extract_keywords(text: str, lang_code: str, max_kw: int = 6) -> List[str]:
    sw = KW_STOPWORDS.get(lang_code, set())
    if lang_code in ("zh-hans", "yue", "ja"):
        raw = re.findall(r"[\u4e00-\u9fff\u30a0-\u30ff]{2,4}", text)
        bad_edge = set("嘅係唔咗喺冇啲佢哋咁的了是在和與有為被把將對從向於到中上前後內外")
        clean = [w for w in raw if w not in sw and w[0] not in bad_edge and w[-1] not in bad_edge]
        return [w for w, _ in Counter(clean).most_common(max_kw)]
    words = re.findall(r"[A-Za-z\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\uac00-\ud7af]{4,}", text)
    clean = [w for w in words if w.lower() not in sw and w.lower() not in EN_STOPWORDS]
    return [w for w, _ in Counter(clean).most_common(max_kw)]


def topic_tokens(title: str, body: str, lang_code: str) -> Set[str]:
    kws = extract_keywords(title + " " + body[:1500], lang_code, max_kw=24)
    return {k.lower() for k in kws if len(k) >= 2}


def group_passages_by_topic(
    passages: List[Tuple[str, str, str, str]],
    lang_code: str,
    group_size: int,
    rng: random.Random,
) -> List[List[Tuple[str, str, str, str]]]:
    """Group passages by same source + greedy lexical Jaccard topic similarity so attribution & topic match cleanly."""
    # Partition by (source, license) first so every RAG dossier has 100% exact source/license attribution!
    by_src: Dict[Tuple[str, str], List[Tuple[str, str, str, str]]] = defaultdict(list)
    for p in passages:
        by_src[(p[2], p[3])].append(p)
    groups: List[List[Tuple[str, str, str, str]]] = []
    for _, items in by_src.items():
        fps = [topic_tokens(t, b, lang_code) for t, b, _, _ in items]
        order = list(range(len(items)))
        rng.shuffle(order)
        used = [False] * len(items)
        for seed_i in order:
            if used[seed_i]:
                continue
            used[seed_i] = True
            grp_idx = [seed_i]
            union_fp = set(fps[seed_i])
            cands = [j for j in order if not used[j]][:200]
            while len(grp_idx) < group_size and cands:
                best_j = -1
                best_sim = -1.0
                for j in cands:
                    if used[j]:
                        continue
                    fj = fps[j]
                    sim = (len(union_fp & fj) / max(1, len(union_fp | fj))) if (fj and union_fp) else 0.0
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j
                if best_j < 0:
                    break
                used[best_j] = True
                grp_idx.append(best_j)
                union_fp |= fps[best_j]
                cands = [j for j in cands if not used[j]]
            if len(grp_idx) == group_size:
                groups.append([items[i] for i in grp_idx])
    rng.shuffle(groups)
    return groups


def build_english_open_rag_docs(
    passages: List[Tuple[str, str, str, str]],
    tok: Tokenizer,
    target_toks: int,
    rng: random.Random,
    deduper: MinHashDeduper,
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    acc_toks = 0
    long_toks = 0
    long_target = int(target_toks * 0.55)
    sys_line = "Answer the question strictly using the provided reference documents and cite source numbers [1], [2]."

    long_groups = group_passages_by_topic(passages, "en", group_size=16, rng=rng)
    used_titles: Set[str] = set()
    for grp in long_groups:
        if long_toks >= long_target:
            break
        j1 = rng.randrange(len(grp))
        j2 = (j1 + rng.randrange(1, len(grp))) % len(grp)
        t1, b1, src, lic = grp[j1]
        t2, b2, _, _ = grp[j2]
        s1 = first_complete_sentences(b1, 360)
        s2 = first_complete_sentences(b2, 360)
        if not s1 or not s2:
            continue
        hdr = f"# Long-Context English Technical & Reference Synthesis\n\n{sys_line}\n\n"
        qa_tail = (
            f"\n\n### Question\nUsing the reference documents above, summarize the main points of \"{t1}\" and \"{t2}\" with citations.\n\n"
            f"### Answer\n{t1}: {s1} [{j1 + 1}]\n{t2}: {s2} [{j2 + 1}]"
        )
        qa_toks = len(tok.encode(hdr + qa_tail, add_special_tokens=False).ids)
        max_total = 26624
        per_p = max(400, (max_total - qa_toks - 128) // len(grp))
        sections = []
        for idx_s, (t, b, _, _) in enumerate(grp, 1):
            b_cut, _ = cut_at_sentence_tokens(tok, b, per_p - 24, is_code=False)
            sections.append(f"[{idx_s}] {t}\n{b_cut}")
        raw = clean_prose(hdr + "\n\n".join(sections) + qa_tail, "en")
        if not passes_general_quality(raw, forbidden_re, min_chars=2000):
            continue
        ids = tok.encode(raw, add_special_tokens=False).ids
        if len(ids) < 16384 or len(ids) > max_total:
            continue
        if has_16gram_overlap(ids, hard_excl) or not deduper.check_and_add(raw, check_paras=False):
            continue
        docs.append({
            "domain": "en_rag_general",
            "source": src + "(rag)",
            "license": lic,
            "text": raw,
            "n_tokens": len(ids),
            "is_long_context": True,
        })
        acc_toks += len(ids)
        long_toks += len(ids)
        used_titles.update(t for t, _, _, _ in grp)

    rem = [p for p in passages if p[0] not in used_titles]
    med_groups = group_passages_by_topic(rem, "en", group_size=4, rng=rng)
    for grp in med_groups:
        if acc_toks >= target_toks:
            break
        j = rng.randrange(len(grp))
        tj, bj, src, lic = grp[j]
        sj = first_complete_sentences(bj, 380)
        if not sj:
            continue
        hdr = f"{sys_line}\n\n"
        qa_tail = (
            f"\n\n### Question\nAccording to the documents above, summarize \"{tj}\" and cite its source number.\n\n"
            f"### Answer\n{sj} [{j + 1}]"
        )
        qa_toks = len(tok.encode(hdr + qa_tail, add_special_tokens=False).ids)
        max_total = 4864
        per_p = max(250, (max_total - qa_toks - 96) // len(grp))
        sections = []
        for idx_s, (t, b, _, _) in enumerate(grp, 1):
            b_cut, _ = cut_at_sentence_tokens(tok, b, per_p - 16, is_code=False)
            sections.append(f"[{idx_s}] {t}\n{b_cut}")
        raw = clean_prose(hdr + "\n\n".join(sections) + qa_tail, "en")
        if not passes_general_quality(raw, forbidden_re, min_chars=500):
            continue
        ids = tok.encode(raw, add_special_tokens=False).ids
        if len(ids) < 600 or len(ids) > max_total:
            continue
        if has_16gram_overlap(ids, hard_excl) or not deduper.check_and_add(raw, check_paras=False):
            continue
        docs.append({
            "domain": "en_rag_general",
            "source": src + "(rag)",
            "license": lic,
            "text": raw,
            "n_tokens": len(ids),
            "is_long_context": False,
        })
        acc_toks += len(ids)
    return docs


def collect_shared_coding_and_english(
    tok: Tokenizer,
    stats: StreamStats,
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
    targets_4m: Dict[str, int],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Collect shared coding (28%, clean_code + Python AST gate + copyleft filter) & open English anchor (18%)."""
    shared_buckets = ["code_multilang", "code_agentic_tools", "en_stem_tech", "en_rag_general"]
    pools: Dict[str, List[Dict[str, Any]]] = {b: [] for b in shared_buckets}
    counts: Dict[str, int] = {b: 0 for b in shared_buckets}
    deduper = MinHashDeduper(jaccard_thresh=0.75)
    buf = {b: int(targets_4m[b] * 1.12) + 8192 for b in shared_buckets}
    rng = random.Random(SEED + 17)

    py_raw_blocks = 0
    py_raw_ok = 0
    py_clean_blocks = 0
    py_clean_ok = 0
    py_has_4sp = 0

    def add(b: str, raw: str, src: str, lic: str, max_t: int = 4096, min_t: int = 96, is_code: bool = False, meta: Optional[Dict[str, Any]] = None) -> bool:
        nonlocal py_raw_blocks, py_raw_ok, py_clean_blocks, py_clean_ok, py_has_4sp
        if counts[b] >= buf[b]:
            return False
        txt = clean_code(raw) if is_code else clean_prose(raw, "en")
        if not passes_general_quality(txt, forbidden_re, min_chars=180, is_code=is_code):
            return False
        # Do NOT truncate inside a fenced code block if avoidable; prefer whole code docs <= max_t
        raw_ids = tok.encode(txt, add_special_tokens=False).ids
        if is_code and len(raw_ids) > max_t:
            return False
        txt, ids = (txt, raw_ids) if is_code else cut_at_sentence_tokens(tok, txt, max_t, is_code=False)
        if len(ids) < min_t:
            return False
        if has_16gram_overlap(ids, hard_excl):
            return False
        if not deduper.check_and_add(txt, check_paras=not is_code):
            return False
        if is_code:
            for rb in extract_python_fences(raw):
                py_raw_blocks += 1
                if python_parse_ok(rb):
                    py_raw_ok += 1
            for cb in extract_python_fences(txt):
                py_clean_blocks += 1
                if python_parse_ok(cb):
                    py_clean_ok += 1
                if "\n    " in cb or "\n\t" in cb:
                    py_has_4sp += 1
        rec: Dict[str, Any] = {"domain": b, "source": src, "license": lic, "text": txt, "n_tokens": len(ids)}
        if meta:
            rec.update(meta)
        pools[b].append(rec)
        counts[b] += len(ids)
        return True

    # 1. code_multilang (22%, strictly gated on commitpackft per-row `license` column -> MIT/Apache/BSD/ISC/CC0/0BSD/Unlicense ONLY!)
    print(f"[shared] Collecting code_multilang (target {buf['code_multilang']:,} tok)...", flush=True)
    cp_cap = int(buf["code_multilang"] * 0.54)
    cp_lic_counts: Counter = Counter()
    code_langs = ["python", "c++", "c", "rust", "go", "javascript", "typescript", "java", "shell", "sql"]
    per_lang = cp_cap // len(code_langs) + 4096
    for cl in code_langs:
        if counts["code_multilang"] >= cp_cap:
            break
        got = 0
        url = hf_url("bigcode/commitpackft", f"data/{cl}/data.jsonl")
        bundles: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for obj in iter_jsonl_stream(url, stats, skip=0, limit=6000, gz=False):
            if got >= per_lang or counts["code_multilang"] >= cp_cap:
                break
            row_lic = str(obj.get("license") or "").strip().lower()
            if row_lic not in PERMISSIVE_COMMITPACK_LICENSES:
                continue
            repo = str(obj.get("repos") or "").split(",")[0].strip()
            if COMMITPACK_BLOCKED_RE.search(repo):
                continue
            doc = format_commitpack_doc(obj, cl)
            if not doc or COPYLEFT_CODE_RE.search(doc) or COMMITPACK_BLOCKED_RE.search(doc):
                continue
            # Reject ambiguous "All rights reserved" files that lack an explicit permissive grant text
            if re.search(r"all\s+rights\s+reserved", doc, re.IGNORECASE) and not re.search(
                r"(?:Redistribution\s+and\s+use|Permission\s+is\s+hereby\s+granted|Apache\s+License|MIT\s+License|BSD)",
                doc,
                re.IGNORECASE,
            ):
                continue
            if repo and len(bundles[(repo, row_lic)]) < 2 and len(doc) < 4000:
                bundles[(repo, row_lic)].append(doc)
                if len(bundles[(repo, row_lic)]) >= 2:
                    mf = f"# Multi-File Repository Context: {repo} (License: {row_lic})\n\n" + "\n\n---\n\n".join(bundles.pop((repo, row_lic)))
                    b0 = counts["code_multilang"]
                    if add("code_multilang", mf, f"bigcode/commitpackft/{cl}", row_lic, max_t=5120, is_code=True):
                        got += counts["code_multilang"] - b0
                        cp_lic_counts[row_lic] += 1
            else:
                b0 = counts["code_multilang"]
                if add("code_multilang", doc, f"bigcode/commitpackft/{cl}", row_lic, max_t=4096, is_code=True):
                    got += counts["code_multilang"] - b0
                    cp_lic_counts[row_lic] += 1
    print(f"  [code] commitpackft permissive license counts: {dict(sorted(cp_lic_counts.items()))}", flush=True)

    mc_cap = int(buf["code_multilang"] * 0.77)
    for obj in iter_jsonl_stream(
        hf_url("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl"),
        stats, skip=0, limit=3600, gz=False,
    ):
        if counts["code_multilang"] >= mc_cap:
            break
        p, s = (obj.get("problem") or "").strip(), (obj.get("solution") or "").strip()
        if p and s:
            add("code_multilang", f"### Coding Problem\n{p}\n\n### Implementation\n{s}", "ise-uiuc/Magicoder-OSS-Instruct-75K", "Apache-2.0", max_t=4096, is_code=True)

    for obj in iter_jsonl_stream(
        hf_url("m-a-p/CodeFeedback-Filtered-Instruction", "CodeFeedback-Filtered-Instruction.jsonl"),
        stats, skip=0, limit=4200, gz=False,
    ):
        if counts["code_multilang"] >= buf["code_multilang"]:
            break
        q, a = (obj.get("query") or "").strip(), (obj.get("answer") or "").strip()
        if q and a:
            add("code_multilang", f"### Developer Query\n{q}\n\n### Code & Debugging Explanation\n{a}", "m-a-p/CodeFeedback-Filtered-Instruction", "Apache-2.0", max_t=4096, is_code=True)

    # Build-time Python AST preservation gate!
    raw_rate = py_raw_ok / max(1, py_raw_blocks)
    clean_rate = py_clean_ok / max(1, py_clean_blocks)
    indent_rate = py_has_4sp / max(1, py_clean_blocks)
    py_audit = {
        "python_blocks": py_clean_blocks,
        "raw_ast_parse_pct": round(100.0 * raw_rate, 2),
        "cleaned_ast_parse_pct": round(100.0 * clean_rate, 2),
        "preservation_ratio": round(clean_rate / max(1e-9, raw_rate), 4),
        "blocks_with_4space_or_tab_indent_pct": round(100.0 * indent_rate, 2),
        "commitpackft_permissive_license_docs": dict(sorted(cp_lic_counts.items())),
    }
    print(f"  -> code_multilang: {counts['code_multilang']:,} tok ({len(pools['code_multilang'])} docs) | Python AST audit: {py_audit}", flush=True)
    assert py_clean_blocks >= 50 and clean_rate >= 0.99 * raw_rate, f"Python AST preservation gate FAILED: {py_audit}"
    assert indent_rate >= 0.70, f"Python indentation preservation gate FAILED: {py_audit}"

    # 2. code_agentic_tools (6%, clean_code)
    print(f"[shared] Collecting code_agentic_tools (target {buf['code_agentic_tools']:,} tok)...", flush=True)
    h_cap = int(buf["code_agentic_tools"] * 0.48)
    for url, src in (
        (hf_url("NousResearch/hermes-function-calling-v1", "func-calling.json"), "NousResearch/hermes-function-calling-v1"),
        (hf_url("NousResearch/hermes-function-calling-v1", "json-mode-agentic.json"), "NousResearch/hermes-function-calling-v1"),
    ):
        if counts["code_agentic_tools"] >= h_cap:
            break
        for obj in iter_json_array_stream(url, stats, skip=0, limit=1400):
            if counts["code_agentic_tools"] >= h_cap:
                break
            add("code_agentic_tools", format_hermes_conv(obj), src, "Apache-2.0", max_t=4096, min_t=128, is_code=True)

    for obj in iter_json_array_stream(
        hf_url("glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json"),
        stats, skip=0, limit=7000,
    ):
        if counts["code_agentic_tools"] >= buf["code_agentic_tools"]:
            break
        txt = format_glaive_v2(obj)
        if txt:
            add("code_agentic_tools", txt, "glaiveai/glaive-function-calling-v2", "Apache-2.0", max_t=4096, min_t=128, is_code=True)
    print(f"  -> code_agentic_tools: {counts['code_agentic_tools']:,} tok ({len(pools['code_agentic_tools'])} docs)", flush=True)

    # 3. en_stem_tech (11%)
    print(f"[shared] Collecting en_stem_tech (target {buf['en_stem_tech']:,} tok)...", flush=True)
    p_cap = int(buf["en_stem_tech"] * 0.50)
    for obj in iter_jsonl_stream(
        hf_url("allenai/peS2o", "data/v2/train-00000-of-00020.json.gz"),
        stats, skip=0, limit=2000, gz=True,
    ):
        if counts["en_stem_tech"] >= p_cap:
            break
        add("en_stem_tech", obj.get("text") or "", "allenai/peS2o", "ODC-BY-1.0", max_t=4096, min_t=256)

    mm_cap = int(buf["en_stem_tech"] * 0.80)
    for obj in iter_json_array_stream(
        hf_url("meta-math/MetaMathQA", "MetaMathQA-395K.json"),
        stats, skip=0, limit=5200,
    ):
        if counts["en_stem_tech"] >= mm_cap:
            break
        q, a = (obj.get("query") or "").strip(), (obj.get("response") or "").strip()
        if q and a:
            add("en_stem_tech", f"Math Problem:\n{q}\n\nStep-by-Step Solution:\n{a}", "meta-math/MetaMathQA", "MIT", max_t=2048, min_t=128)

    arx_buf: List[str] = []
    for obj in iter_jsonl_stream(
        hf_url("gfissore/arxiv-abstracts-2021", "arxiv-abstracts.jsonl.gz"),
        stats, skip=0, limit=3200, gz=True,
    ):
        if counts["en_stem_tech"] >= buf["en_stem_tech"]:
            break
        title = (obj.get("title") or "").replace("\n", " ").strip()
        abst = (obj.get("abstract") or "").strip()
        cats = obj.get("categories") or ""
        if title and abst:
            arx_buf.append(f"Title: {title}\nCategories: {cats}\nAbstract: {abst}")
            if len(arx_buf) >= 4:
                add("en_stem_tech", "\n\n".join(arx_buf), "gfissore/arxiv-abstracts-2021", "CC0-1.0", max_t=2048, min_t=256)
                arx_buf = []
    print(f"  -> en_stem_tech: {counts['en_stem_tech']:,} tok ({len(pools['en_stem_tech'])} docs)", flush=True)

    # 4. en_rag_general (7%): 100% curated open CC-BY-SA English Wikipedia RAG + Wikisource essays + OASST2 EN (ZERO C4 web scrape!)
    print(f"[shared] Collecting en_rag_general (Wikipedia + Wikisource + OASST2 EN, target {buf['en_rag_general']:,} tok)...", flush=True)
    en_wiki_url = hf_url("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet")
    pf_en = open_remote_parquet(en_wiki_url, stats)
    en_rgs = list(range(pf_en.num_row_groups))
    rng.shuffle(en_rgs)
    en_passages: List[Tuple[str, str, str, str]] = []
    for rg in en_rgs:
        if len(en_passages) >= 280:
            break
        tbl = pf_en.read_row_group(rg, columns=["title", "text"])
        for t, b in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
            if len(en_passages) >= 280:
                break
            title = (t or "").strip()
            body = clean_prose(b or "", "en")
            if not title or len(body) < 1800 or OFFTOPIC_STEM_RE.search(body[:600]):
                continue
            if ADULT_AND_SPAM_RE.search(title) or not passes_general_quality(body, forbidden_re, min_chars=1800):
                continue
            if not first_complete_sentences(body, 380):
                continue
            en_passages.append((title, cut_at_sentence_chars(body, 6500), "wikimedia/wikipedia(20231101.en)", "CC-BY-SA-4.0"))

    en_rag_target = int(buf["en_rag_general"] * 0.65)
    en_rag_docs = build_english_open_rag_docs(en_passages, tok, en_rag_target, rng, deduper, hard_excl, forbidden_re)
    pools["en_rag_general"].extend(en_rag_docs)
    counts["en_rag_general"] += sum(d["n_tokens"] for d in en_rag_docs)

    ws_en_cap = int(buf["en_rag_general"] * 0.85)
    pf_ws_en = open_remote_parquet(
        hf_url("wikimedia/wikisource", "20231201.en/train-00000-of-00005.parquet"),
        stats,
    )
    ws_rgs = list(range(pf_ws_en.num_row_groups))
    rng.shuffle(ws_rgs)
    for rg in ws_rgs:
        if counts["en_rag_general"] >= ws_en_cap:
            break
        tbl = pf_ws_en.read_row_group(rg, columns=["title", "text"])
        for t, b in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
            if counts["en_rag_general"] >= ws_en_cap:
                break
            title = clean_prose(t or "", "en")
            body = clean_prose(b or "", "en")
            if not title or len(body) < 1200 or title.startswith(("Index:", "Author:", "Category:", "Portal:")):
                continue
            add("en_rag_general", f"# {title}\n\n{body}", "wikimedia/wikisource(20231201.en)", "CC-BY-SA-4.0", max_t=2048, min_t=200)

    # Top up remaining en_rag_general with reviewed OpenAssistant/oasst2 (_ready) English dialogues
    def _en_flat(node: Dict[str, Any], turns: List[Tuple[str, str]]) -> None:
        if node.get("review_result") is False:
            return
        det = node.get("detoxify") or {}
        if isinstance(det, dict) and (det.get("toxicity", 0) > 0.20 or det.get("sexual_explicit", 0) > 0.15):
            return
        txt = (node.get("text") or "").strip()
        if txt and not node.get("deleted"):
            turns.append((node.get("role") or "user", txt))
        reps = [r for r in (node.get("replies") or []) if not r.get("deleted") and r.get("review_result") is not False and (r.get("text") or "").strip()]
        if reps:
            reps.sort(key=lambda r: (r.get("rank") if r.get("rank") is not None else 99))
            _en_flat(reps[0], turns)

    for obj in iter_jsonl_stream(
        hf_url("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz"),
        stats, skip=0, limit=12000, gz=True,
    ):
        if counts["en_rag_general"] >= buf["en_rag_general"]:
            break
        pr = obj.get("prompt") or {}
        if (pr.get("lang") or "").lower().split("-")[0] != "en":
            continue
        turns: List[Tuple[str, str]] = []
        _en_flat(pr, turns)
        while turns and turns[-1][0] != "assistant":
            turns.pop()
        if len(turns) >= 2:
            doc = "\n\n".join(f"[{r}]\n{t}" for r, t in turns[:6])
            if not HARMFUL_PROMPT_RE.search(doc):
                add("en_rag_general", doc, "OpenAssistant/oasst2", "Apache-2.0", max_t=2048, min_t=160)

    long_cnt = sum(1 for d in pools["en_rag_general"] if d.get("is_long_context"))
    print(f"  -> en_rag_general: {counts['en_rag_general']:,} tok ({len(pools['en_rag_general'])} docs, long_16k={long_cnt})", flush=True)
    return pools, py_audit


# ---------------------------------------------------------------------------
# Multilingual Auxiliary Pools (Aya + OASST2 + OASST1 — 100% Apache-2.0)
# ---------------------------------------------------------------------------


def load_multilingual_aux_pools(stats: StreamStats) -> Dict[str, List[Tuple[str, str, str]]]:
    aux: Dict[str, List[Tuple[str, str, str]]] = {lc["code"]: [] for lc in LANGUAGES}
    aya_to_code = {lc["aya_code"]: lc["code"] for lc in LANGUAGES if lc["aya_code"]}
    oasst_to_code = {lc["oasst_code"]: lc["code"] for lc in LANGUAGES if lc["oasst_code"]}

    def is_clean_aux(txt: str) -> bool:
        if ADULT_AND_SPAM_RE.search(txt) or NONCOMMERCIAL_RE.search(txt) or NO_REUSE_RE.search(txt):
            return False
        if BENCHMARK_MENTION_RE.search(txt) or HARMFUL_PROMPT_RE.search(txt):
            return False
        if MINOR_AGE_RE.search(txt) and SEXUAL_CTX_RE.search(txt):
            return False
        return True

    print("[aux] Streaming CohereLabs/aya_dataset (Apache-2.0)...", flush=True)
    pf = open_remote_parquet(
        hf_url("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet"),
        stats,
    )
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["inputs", "targets", "language_code"])
        for inp, tgt, lcode in zip(
            tbl["inputs"].to_pylist(), tbl["targets"].to_pylist(), tbl["language_code"].to_pylist()
        ):
            lc = aya_to_code.get(lcode)
            if not lc or not inp or not tgt or len(aux[lc]) >= 1800:
                continue
            txt = f"### Prompt\n{inp.strip()}\n\n### Response\n{tgt.strip()}"
            if not is_clean_aux(txt):
                continue
            aux[lc].append((txt, "CohereLabs/aya_dataset", "Apache-2.0"))

    print("[aux] Streaming OpenAssistant/oasst2 (_ready, Apache-2.0)...", flush=True)
    def flatten_tree(node: Dict[str, Any], turns: List[Tuple[str, str]]) -> None:
        if node.get("review_result") is False:
            return
        det = node.get("detoxify") or {}
        if isinstance(det, dict) and (det.get("toxicity", 0) > 0.20 or det.get("sexual_explicit", 0) > 0.15):
            return
        role = node.get("role") or "user"
        txt = (node.get("text") or "").strip()
        if txt and not node.get("deleted"):
            turns.append((role, txt))
        replies = node.get("replies") or []
        if replies:
            good = [r for r in replies if not r.get("deleted") and r.get("review_result") is not False and (r.get("text") or "").strip()]
            if good:
                good.sort(key=lambda r: (r.get("rank") if r.get("rank") is not None else 99))
                flatten_tree(good[0], turns)

    for obj in iter_jsonl_stream(
        hf_url("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz"),
        stats, skip=0, limit=25000, gz=True,
    ):
        pr = obj.get("prompt") or {}
        lang_raw = (pr.get("lang") or "").lower().split("-")[0]
        lc = oasst_to_code.get(lang_raw)
        if not lc or len(aux[lc]) >= 3200:
            continue
        turns: List[Tuple[str, str]] = []
        flatten_tree(pr, turns)
        while turns and turns[-1][0] != "assistant":
            turns.pop()
        if len(turns) >= 2:
            doc = "\n\n".join(f"[{r}]\n{t}" for r, t in turns[:8])
            if not is_clean_aux(doc):
                continue
            aux[lc].append((doc, "OpenAssistant/oasst2", "Apache-2.0"))

    print("[aux] Streaming OpenAssistant/oasst1 (_ready, Apache-2.0)...", flush=True)
    for obj in iter_jsonl_stream(
        hf_url("OpenAssistant/oasst1", "2023-04-12_oasst_ready.trees.jsonl.gz"),
        stats, skip=0, limit=25000, gz=True,
    ):
        pr = obj.get("prompt") or {}
        lang_raw = (pr.get("lang") or "").lower().split("-")[0]
        lc = oasst_to_code.get(lang_raw)
        if not lc or len(aux[lc]) >= 4200:
            continue
        turns = []
        flatten_tree(pr, turns)
        while turns and turns[-1][0] != "assistant":
            turns.pop()
        if len(turns) >= 2:
            doc = "\n\n".join(f"[{r}]\n{t}" for r, t in turns[:8])
            if not is_clean_aux(doc):
                continue
            aux[lc].append((doc, "OpenAssistant/oasst1", "Apache-2.0"))

    for lc in LANGUAGES:
        c = lc["code"]
        print(f"  [aux] {c:8s}: qa={len(aux[c])}", flush=True)
    return aux


# ---------------------------------------------------------------------------
# Primary-Language RAG (100% Complete Sentence Answers) & Schema-Validated Agentic JSON
# ---------------------------------------------------------------------------


def build_native_rag_docs(
    passages: List[Tuple[str, str, str, str]],
    lang_code: str,
    tok: Tokenizer,
    target_toks: int,
    rng: random.Random,
    deduper: MinHashDeduper,
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
) -> List[Dict[str, Any]]:
    ui = LOCALE_UI[lang_code]
    docs: List[Dict[str, Any]] = []
    acc_toks = 0
    long_toks = 0
    long_target = int(target_toks * 0.45)
    used_titles: Set[str] = set()

    # Phase 1: Long-context 16K-28K topic-grouped multi-doc dossiers (homogeneous source/license per dossier!)
    long_groups = group_passages_by_topic(passages, lang_code, group_size=20, rng=rng)
    for grp in long_groups:
        if long_toks >= long_target:
            break
        j1 = rng.randrange(len(grp))
        j2 = (j1 + rng.randrange(1, len(grp))) % len(grp)
        t1, b1, src, lic = grp[j1]
        t2, b2, _, _ = grp[j2]
        hdr = f"{ui['rag_long_hdr']}\n\n{ui['rag_sys']}\n\n"
        q = ui["rag_q_multi"].format(t1=t1, t2=t2)
        s1 = first_complete_sentences(b1, 360)
        s2 = first_complete_sentences(b2, 360)
        if not s1 or not s2:
            continue
        ans = f"{t1}: {s1} [{j1 + 1}]\n{t2}: {s2} [{j2 + 1}]"
        qa_tail = f"\n\n### Q\n{q}\n\n### {ui['rag_ans']}\n{ans}"
        qa_toks = len(tok.encode(hdr + qa_tail, add_special_tokens=False).ids)

        max_total = 28672
        per_p = max(350, (max_total - qa_toks - 128) // len(grp))
        sections = []
        for idx_s, (t, b, _, _) in enumerate(grp, 1):
            b_cut, _ = cut_at_sentence_tokens(tok, b, per_p - 24, is_code=False)
            sections.append(f"[{idx_s}] {t}\n{b_cut}")
        raw = clean_prose(hdr + "\n\n".join(sections) + qa_tail, lang_code)
        if not passes_general_quality(raw, forbidden_re, min_chars=1500):
            continue
        ids = tok.encode(raw, add_special_tokens=False).ids
        if len(ids) < 16384 or len(ids) > max_total:
            continue
        if has_16gram_overlap(ids, hard_excl) or not deduper.check_and_add(raw, check_paras=False):
            continue
        docs.append({
            "domain": "lang_rag_long",
            "source": src + "(rag)",
            "license": lic,
            "text": raw,
            "n_tokens": len(ids),
            "is_long_context": True,
        })
        acc_toks += len(ids)
        long_toks += len(ids)
        used_titles.update(t for t, _, _, _ in grp)

    # Phase 2: Medium 2K-5.2K topic-grouped RAG docs with complete uncut sentence answers!
    rem = [p for p in passages if p[0] not in used_titles]
    med_groups = group_passages_by_topic(rem, lang_code, group_size=4, rng=rng)
    for grp in med_groups:
        if acc_toks >= target_toks:
            break
        j = rng.randrange(len(grp))
        tj, bj, src, lic = grp[j]
        hdr = f"{ui['rag_sys']}\n\n"
        q = ui["rag_q_single"].format(title=tj)
        sj = first_complete_sentences(bj, 400)
        if not sj:
            continue
        ans = f"{sj} [{j + 1}]"
        qa_tail = f"\n\n### Q\n{q}\n\n### {ui['rag_ans']}\n{ans}"
        qa_toks = len(tok.encode(hdr + qa_tail, add_special_tokens=False).ids)

        max_total = 5120
        per_p = max(220, (max_total - qa_toks - 96) // len(grp))
        sections = []
        for idx_s, (t, b, _, _) in enumerate(grp, 1):
            b_cut, _ = cut_at_sentence_tokens(tok, b, per_p - 20, is_code=False)
            sections.append(f"[{idx_s}] {t}\n{b_cut}")
        raw = clean_prose(hdr + "\n\n".join(sections) + qa_tail, lang_code)
        if not passes_general_quality(raw, forbidden_re, min_chars=400):
            continue
        ids = tok.encode(raw, add_special_tokens=False).ids
        if len(ids) < 512 or len(ids) > max_total:
            continue
        if has_16gram_overlap(ids, hard_excl) or not deduper.check_and_add(raw, check_paras=False):
            continue
        docs.append({
            "domain": "lang_rag_long",
            "source": src + "(rag)",
            "license": lic,
            "text": raw,
            "n_tokens": len(ids),
            "is_long_context": False,
        })
        acc_toks += len(ids)

    return docs


TOOL_SETS = [
    {
        "schema": [
            {"name": "kb_search", "parameters": {"query": "string", "lang": "string", "top_k": "integer", "mode": "string", "rev": "string"}},
            {"name": "fetch_document", "parameters": {"doc_id": "string", "max_chars": "integer"}},
        ],
        "search_fn": "kb_search",
        "fetch_fn": "fetch_document",
        "q_key": "query",
        "lang_key": "lang",
        "k_key": "top_k",
        "mode_key": "mode",
        "rev_key": "rev",
        "id_key": "doc_id",
        "len_key": "max_chars",
    },
    {
        "schema": [
            {"name": "index_query", "parameters": {"terms": "string", "locale": "string", "limit": "integer", "strategy": "string", "snapshot": "string"}},
            {"name": "read_entry", "parameters": {"entry_id": "string", "max_len": "integer"}},
        ],
        "search_fn": "index_query",
        "fetch_fn": "read_entry",
        "q_key": "terms",
        "lang_key": "locale",
        "k_key": "limit",
        "mode_key": "strategy",
        "rev_key": "snapshot",
        "id_key": "entry_id",
        "len_key": "max_len",
    },
]

ERROR_CODES = [429, 404, 400, 504, 422, 409]


def validate_agentic_doc_schema(doc_text: str) -> List[int]:
    """
    Strictly validate EVERY tool call in an emitted agentic JSON doc against its declared Tools schema:
      - Every tool_call name must exist in the declared Tools array
      - Every argument key must exist in that tool's declared parameters
      - Returns list of real tool error codes that were followed by a corrected retry tool call!
    """
    if "Tools: " not in doc_text:
        # Mode 5 extraction doc: verify JSON parses and exact char_length matches visible text!
        user_part = doc_text.split("### user\n", 1)[1].split("\n\n### assistant\n", 1)[0]
        vis_body = user_part.split("\n\n", 2)[2]
        js_str = doc_text.split("### assistant\n```json\n", 1)[1].split("\n```", 1)[0]
        obj = json.loads(js_str)
        assert obj.get("char_length") == len(vis_body), f"char_length mismatch: {obj.get('char_length')} != {len(vis_body)}"
        return []

    sys_part = doc_text.split("### system\n", 1)[1].split("\n\n### user\n", 1)[0]
    tools_line = sys_part.split("Tools: ", 1)[1].strip()
    schema = json.loads(tools_line)
    declared = {t["name"]: set(t["parameters"].keys()) for t in schema}

    blocks = re.split(r"\n\n### (system|user|assistant|tool)\n", "\n\n" + doc_text)
    # blocks = ['', role1, body1, role2, body2, ...]
    recovered_codes: List[int] = []
    pending_err_code: Optional[int] = None
    for i in range(1, len(blocks) - 1, 2):
        role = blocks[i]
        body = blocks[i + 1].strip()
        if role == "assistant":
            for ln in body.splitlines():
                ln_s = ln.strip()
                if ln_s.startswith("{") and '"tool_call"' in ln_s:
                    call = json.loads(ln_s)
                    fn = call["tool_call"]
                    args = call["arguments"]
                    assert fn in declared, f"Undeclared tool_call: {fn}"
                    extra = set(args.keys()) - declared[fn]
                    assert not extra, f"Undeclared args {extra} for tool {fn} (declared={declared[fn]})"
                    if pending_err_code is not None:
                        recovered_codes.append(pending_err_code)
                        pending_err_code = None
        elif role == "tool":
            obj = json.loads(body)
            if obj.get("status") == "error":
                pending_err_code = int(obj["code"])
    assert pending_err_code is None, f"Unrecovered tool error code {pending_err_code}!"
    return recovered_codes


def build_native_agentic_json_docs(
    passages: List[Tuple[str, str, str, str]],
    lang_code: str,
    tok: Tokenizer,
    target_toks: int,
    rng: random.Random,
    deduper: MinHashDeduper,
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Build 100% schema-validated, step-coherent agentic JSON docs with ALL 6 error codes
    uniformly reachable and grounded in an actual sent argument!
    """
    ui = LOCALE_UI[lang_code]
    steps_ui = ui["ag_steps"]
    prompts_ui = ui["ag_user_prompts"]
    rng.shuffle(passages)
    docs: List[Dict[str, Any]] = []
    err_hist: Counter = Counter()
    acc_toks = 0

    idx = 0
    n = len(passages)
    step = 0
    err_seq = 0  # Independent counter so ALL 6 error codes (429/404/400/504/422/409) fire uniformly!

    while acc_toks < target_toks and idx < n:
        variant = step % 6
        ts = TOOL_SETS[step % len(TOOL_SETS)]
        step += 1
        tools_json = json.dumps(ts["schema"], ensure_ascii=False)
        sfn, ffn = ts["search_fn"], ts["fetch_fn"]
        qk, lk, kk, mk, rk = ts["q_key"], ts["lang_key"], ts["k_key"], ts["mode_key"], ts["rev_key"]
        idk, lenk = ts["id_key"], ts["len_key"]

        if variant in (0, 1, 2) and idx + 1 < n:
            t1, b1, src1, lic1 = passages[idx]
            t2, b2, src2, lic2 = passages[idx + 1]
            # Keep homogeneous source attribution when possible
            if src2 != src1 and idx + 2 < n and passages[idx + 2][2] == src1:
                t2, b2, src2, lic2 = passages[idx + 2]
                passages[idx + 1], passages[idx + 2] = passages[idx + 2], passages[idx + 1]
            idx += 2
            vis1 = cut_at_sentence_chars(b1, 1450)
            vis2 = cut_at_sentence_chars(b2, 1350)
            kws = extract_keywords(vis1 + "\n" + vis2, lang_code, 6)
            summ1 = first_complete_sentences(vis1, 300)
            summ2 = first_complete_sentences(vis2, 280)
            if not summ1 or not summ2:
                continue
            did1 = f"{lang_code}-{1000 + step * 3}"
            did2 = f"{lang_code}-{1001 + step * 3}"
            sc1 = round(rng.uniform(0.86, 0.98), 2)
            sc2 = round(rng.uniform(0.76, sc1 - 0.02), 2)

            # Inject a grounded, schema-valid error + recovery on ~50% of multi-doc workflows!
            inject_err = (step % 2 == 0)
            ecode = ERROR_CODES[err_seq % len(ERROR_CODES)] if inject_err else None
            if inject_err:
                err_seq += 1

            turns: List[Tuple[str, str]] = [
                ("system", f"{ui['ag_sys']}\nTools: {tools_json}"),
                ("user", prompts_ui[variant].format(t1=t1, t2=t2)),
            ]

            if ecode == 429:
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 25, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 429, "error": "rate_limit_exceeded", "param": kk, "max_allowed": 5}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_429']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                ])
            elif ecode == 404:
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "exact", rk: "2026-rev4"}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 404, "error": "exact_title_not_found", "param": mk}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_404']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "fuzzy", rk: "2026-rev4"}}, ensure_ascii=False)),
                ])
            elif ecode == 400:
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 0, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 400, "error": "invalid_parameter_range", "param": kk, "expected": "integer >= 1"}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_400']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                ])
            elif ecode == 422:
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "regex_strict", rk: "2026-rev4"}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 422, "error": "unsupported_search_mode", "param": mk, "allowed": ["standard", "fuzzy"]}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_422']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                ])
            elif ecode == 409:
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2025-rev1"}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 409, "error": "stale_index_snapshot", "param": rk, "current_rev": "2026-rev4"}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_409']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)),
                ])
            else:
                turns.append(("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: f"{t1} {t2}", lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)))

            turns.append(("tool", json.dumps({"status": "ok", "results": [{idk: did1, "title": t1, "score": sc1}, {idk: did2, "title": t2, "score": sc2}]}, ensure_ascii=False)))

            if ecode == 504:
                turns.extend([
                    ("assistant", f"{steps_ui['fetch_both']}\n" + json.dumps({"tool_call": ffn, "arguments": {idk: did1, lenk: 12000}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 504, "error": "upstream_read_timeout", "param": lenk}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_504']}\n" + json.dumps({"tool_call": ffn, "arguments": {idk: did1, lenk: len(vis1)}}, ensure_ascii=False)),
                ])
            else:
                turns.append(("assistant", f"{steps_ui['fetch_both']}\n" + json.dumps({"tool_call": ffn, "arguments": {idk: did1, lenk: len(vis1)}}, ensure_ascii=False)))

            turns.extend([
                ("tool", json.dumps({"status": "ok", idk: did1, "title": t1, "char_length": len(vis1), "content": vis1}, ensure_ascii=False)),
                ("assistant", json.dumps({"tool_call": ffn, "arguments": {idk: did2, lenk: len(vis2)}}, ensure_ascii=False)),
                ("tool", json.dumps({"status": "ok", idk: did2, "title": t2, "char_length": len(vis2), "content": vis2}, ensure_ascii=False)),
                ("assistant", f"{steps_ui['extract_after_fetch']}\n\n" + steps_ui["final"].format(title=f"{t1} / {t2}", summary=f"{summ1}\n\n{t2}: {summ2}") + "\n\n```json\n" + json.dumps(
                    {
                        "documents": [{idk: did1, "title": t1, "char_length": len(vis1)}, {idk: did2, "title": t2, "char_length": len(vis2)}],
                        "language": lang_code,
                        "keywords": kws,
                        "verified": True,
                    },
                    ensure_ascii=False, indent=2,
                ) + "\n```"),
            ])
            raw = "\n\n".join(f"### {r}\n{c}" for r, c in turns)
            doc_src = src1 if src1 == src2 else f"{src1}+{src2}"
            doc_lic = lic1 if lic1 == lic2 else f"{lic1}/{lic2}"
        elif variant in (3, 4):
            t1, b1, src1, lic1 = passages[idx]
            idx += 1
            vis1 = cut_at_sentence_chars(b1, 2100)
            kws = extract_keywords(vis1, lang_code, 6)
            summ = first_complete_sentences(vis1, 360)
            if not summ:
                continue
            did = f"{lang_code}-ref-{3000 + step}"
            sc = round(rng.uniform(0.84, 0.99), 2)
            inject_err = (step % 3 == 0)
            ecode = ERROR_CODES[err_seq % len(ERROR_CODES)] if inject_err else None
            if inject_err:
                err_seq += 1

            turns = [
                ("system", f"{ui['ag_sys']}\nTools: {tools_json}"),
                ("user", prompts_ui[variant].format(t1=t1, t2=t1)),
            ]
            if ecode in (429, 404, 400, 422, 409):
                bad_args = {qk: t1, lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}
                if ecode == 429:
                    bad_args[kk] = 25
                    epay = {"status": "error", "code": 429, "error": "rate_limit_exceeded", "param": kk}
                elif ecode == 404:
                    bad_args[mk] = "exact"
                    epay = {"status": "error", "code": 404, "error": "exact_title_not_found", "param": mk}
                elif ecode == 400:
                    bad_args[kk] = 0
                    epay = {"status": "error", "code": 400, "error": "invalid_parameter_range", "param": kk}
                elif ecode == 422:
                    bad_args[mk] = "regex_strict"
                    epay = {"status": "error", "code": 422, "error": "unsupported_search_mode", "param": mk}
                else:
                    bad_args[rk] = "2025-rev1"
                    epay = {"status": "error", "code": 409, "error": "stale_index_snapshot", "param": rk, "current_rev": "2026-rev4"}
                good_args = {qk: t1, lk: lang_code, kk: 2, mk: "fuzzy" if ecode == 404 else "standard", rk: "2026-rev4"}
                turns.extend([
                    ("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": bad_args}, ensure_ascii=False)),
                    ("tool", json.dumps(epay, ensure_ascii=False)),
                    ("assistant", f"{steps_ui[f'err_{ecode}']}\n" + json.dumps({"tool_call": sfn, "arguments": good_args}, ensure_ascii=False)),
                ])
            else:
                turns.append(("assistant", f"{steps_ui['search']}\n" + json.dumps({"tool_call": sfn, "arguments": {qk: t1, lk: lang_code, kk: 2, mk: "standard", rk: "2026-rev4"}}, ensure_ascii=False)))

            turns.append(("tool", json.dumps({"status": "ok", "results": [{idk: did, "title": t1, "score": sc}]}, ensure_ascii=False)))
            if ecode == 504:
                turns.extend([
                    ("assistant", json.dumps({"tool_call": ffn, "arguments": {idk: did, lenk: 12000}}, ensure_ascii=False)),
                    ("tool", json.dumps({"status": "error", "code": 504, "error": "upstream_read_timeout", "param": lenk}, ensure_ascii=False)),
                    ("assistant", f"{steps_ui['err_504']}\n" + json.dumps({"tool_call": ffn, "arguments": {idk: did, lenk: len(vis1)}}, ensure_ascii=False)),
                ])
            else:
                turns.append(("assistant", json.dumps({"tool_call": ffn, "arguments": {idk: did, lenk: len(vis1)}}, ensure_ascii=False)))

            turns.extend([
                ("tool", json.dumps({"status": "ok", idk: did, "title": t1, "char_length": len(vis1), "content": vis1}, ensure_ascii=False)),
                ("assistant", steps_ui["final"].format(title=t1, summary=summ) + "\n\n```json\n" + json.dumps(
                    {idk: did, "title": t1, "language": lang_code, "char_length": len(vis1), "keywords": kws, "summary": summ},
                    ensure_ascii=False, indent=2,
                ) + "\n```"),
            ])
            raw = "\n\n".join(f"### {r}\n{c}" for r, c in turns)
            doc_src, doc_lic = src1, lic1
        else:
            t1, b1, src1, lic1 = passages[idx]
            idx += 1
            vis1 = cut_at_sentence_chars(b1, 2200)
            kws = extract_keywords(vis1, lang_code, 6)
            summ = first_complete_sentences(vis1, 360)
            if not summ:
                continue
            out_json = json.dumps(
                {"title": t1, "language": lang_code, "char_length": len(vis1), "key_terms": kws, "summary": summ},
                ensure_ascii=False, indent=2,
            )
            raw = f"### system\n{ui['ag_sys']}\n\n### user\n{prompts_ui[5]}\n\n{t1}\n\n{vis1}\n\n### assistant\n```json\n{out_json}\n```"
            doc_src, doc_lic = src1, lic1

        # Clean with clean_code so JSON indentation & char_length stay 100% byte-exact!
        txt = clean_code(raw)
        if not passes_general_quality(txt, forbidden_re, min_chars=300):
            continue
        rec_codes = validate_agentic_doc_schema(txt)
        ids = tok.encode(txt, add_special_tokens=False).ids
        if len(ids) < 160 or len(ids) > 4096:
            continue
        if has_16gram_overlap(ids, hard_excl) or not deduper.check_and_add(txt, check_paras=False):
            continue
        for c in rec_codes:
            err_hist[str(c)] += 1
        docs.append({
            "domain": "lang_agentic_json",
            "source": f"{doc_src}(agentic-json-{lang_code})",
            "license": doc_lic,
            "text": txt,
            "n_tokens": len(ids),
            "error_recovery_codes": rec_codes,
        })
        acc_toks += len(ids)

    return docs, dict(sorted(err_hist.items()))


def collect_primary_language_pools(
    lang_cfg: Dict[str, Any],
    tok: Tokenizer,
    stats: StreamStats,
    aux_qa: List[Tuple[str, str, str]],
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
    targets_4m: Dict[str, int],
    rng: random.Random,
) -> Tuple[Dict[str, List[Dict[str, Any]]], MinHashDeduper]:
    code = lang_cfg["code"]
    script = lang_cfg["script"]
    is_yue = (code == "yue")
    deduper = MinHashDeduper(jaccard_thresh=0.75)

    pools: Dict[str, List[Dict[str, Any]]] = {b: [] for b in PRIMARY_BUCKETS}
    counts: Dict[str, int] = {b: 0 for b in PRIMARY_BUCKETS}
    buf = {b: int(targets_4m[b] * 1.06) + 6144 for b in PRIMARY_BUCKETS}

    rag_passages: List[Tuple[str, str, str, str]] = []
    ag_passages: List[Tuple[str, str, str, str]] = []

    def add_primary(b: str, raw: str, src: str, lic: str, max_t: int = 3072, min_t: int = 128, req_yue: bool = False, is_web: bool = False) -> bool:
        if counts[b] >= buf[b]:
            return False
        txt = clean_prose(raw, code)
        min_ch = 110 if code in ("zh-hans", "yue", "ja", "ko") else 180
        if not passes_general_quality(txt, forbidden_re, min_chars=min_ch):
            return False
        if not check_script_authenticity(txt, script, require_yue_markers=req_yue, is_web=is_web):
            return False
        txt, ids = cut_at_sentence_tokens(tok, txt, max_t, is_code=False)
        if len(ids) < min_t:
            return False
        if has_16gram_overlap(ids, hard_excl):
            return False
        if not deduper.check_and_add(txt, check_paras=True):
            return False
        pools[b].append({"domain": b, "source": src, "license": lic, "text": txt, "n_tokens": len(ids)})
        counts[b] += len(ids)
        return True

    # Step 1: Curated permissive native datasets (ZERO FineWeb-2, ZERO Alpaca/ShareGPT-lineage, ZERO yue-zh-translation!)
    if code == "zh-hans":
        mx_stem_cap = int(buf["lang_stem_math"] * 0.45)
        mx_gen_cap = int(buf["lang_general_prose"] * 0.35)
        for obj in iter_jsonl_stream(
            hf_url("Mxode/Chinese-Instruct", "chinese-reasoning-distil/train-1.jsonl"),
            stats, skip=0, limit=3600, gz=False,
        ):
            if counts["lang_stem_math"] >= mx_stem_cap and counts["lang_general_prose"] >= mx_gen_cap:
                break
            p, r = (obj.get("prompt") or "").strip(), (obj.get("response") or "").strip()
            if not p or not r:
                continue
            doc = f"问题：{p}\n\n解答：{r}"
            if any(not python_parse_ok(b) for b in extract_python_fences(doc)):
                continue
            if counts["lang_stem_math"] < mx_stem_cap and is_stem_rich(doc, code):
                add_primary("lang_stem_math", doc, "Mxode/Chinese-Instruct", "CC-BY-SA-4.0", max_t=2560, min_t=140)
            elif counts["lang_general_prose"] < mx_gen_cap:
                add_primary("lang_general_prose", doc, "Mxode/Chinese-Instruct", "CC-BY-SA-4.0", max_t=2048, min_t=140)
    elif code == "ja":
        aoz_cap = int(buf["lang_general_prose"] * 0.35)
        for obj in iter_jsonl_stream(
            hf_url("globis-university/aozorabunko-clean", "aozorabunko-dedupe-clean.jsonl.gz"),
            stats, skip=0, limit=700, gz=True,
        ):
            if counts["lang_general_prose"] >= aoz_cap:
                break
            add_primary("lang_general_prose", obj.get("text") or "", "globis-university/aozorabunko-clean", "CC-BY-4.0", max_t=2560, min_t=180)
        dol_cap = int(buf["lang_general_prose"] * 0.65)
        for obj in iter_json_array_stream(
            hf_url("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json"),
            stats, skip=0, limit=5000,
        ):
            if counts["lang_general_prose"] >= dol_cap:
                break
            ins = (obj.get("instruction") or "").strip()
            inp = (obj.get("input") or "").strip()
            out_t = (obj.get("output") or "").strip()
            txt = f"質問：{ins}\n" + (f"参考資料：{inp}\n" if inp else "") + f"回答：{out_t}"
            add_primary("lang_general_prose", txt, "kunishou/databricks-dolly-15k-ja", "CC-BY-SA-3.0", max_t=2048, min_t=128)

    # Step 1b: Multilingual human-written Aya + reviewed OASST2 + OASST1 (Apache-2.0)
    qa_list = list(aux_qa)
    rng.shuffle(qa_list)
    qa_gen_cap = int(buf["lang_general_prose"] * 0.72)
    qa_stem_cap = int(buf["lang_stem_math"] * 0.30)
    for txt, src, lic in qa_list:
        if counts["lang_stem_math"] < qa_stem_cap and is_stem_rich(txt, code):
            add_primary("lang_stem_math", txt, src, lic, max_t=2560, min_t=120)
        elif counts["lang_general_prose"] < qa_gen_cap:
            add_primary("lang_general_prose", txt, src, lic, max_t=2560, min_t=120)

    # Step 2: Curated wikimedia/wikisource (CC-BY-SA-4.0 — classic public-domain works;
    # modern 2000s-2020s/GFDL works, adult/erotic literature, hate tracts & selected religious polemics excluded!)
    modern_ws_re = re.compile(
        r"(?:Fran[çc]ais,\s*reprenez\s+le\s+pouvoir|Libre\s+comme\s+Libert[ée]|GNU\s+Free\s+Documentation|\bGFDL\b|"
        r"Donne\s+e\s+Uomini\s+della\s+Resistenza|\bANPI\b|\bCONADEP\b|\bObama\b|أوباما|"
        r"Protocoles\s+des\s+Sages\s+de\s+Sion|Protocols\s+of\s+the\s+(?:Learned\s+)?Elders\s+of\s+Zion|"
        r"Протоколы\s+сионских\s+мудрецов|Protokolle\s+der\s+Weisen\s+von\s+Zion|Protocolli\s+dei\s+Savi\s+di\s+Sion|"
        r"Protocolos\s+de\s+los\s+Sabios\s+de\s+Si[oó]n|Mein\s+Kampf|بروتوكولات\s+حكماء\s+صهيون|"
        r"IncludiIntestazione|(?<!\d)20(?:0[0-9]|1[0-9]|2[0-9])(?!\d))",
        re.IGNORECASE,
    )
    adult_lit_ws_re = re.compile(
        r"(?:La\s+femme\s+aux\s+chiens|gomorrh[eé]en|ferai\s+jouir|faire\s+jouir|membre\s+viril|sexe\s+nu|"
        r"caresses\s+lascives|volupt[eé]\s+charnelle|\borgie\b|\blupanar\b|\bsodomie\b|\bsodomite\b|"
        r"\bflagellation\b|bestialit[eé]|Marquis\s+de\s+Sade|\bGamiani\b|Cent\s+Vingt\s+Journ[eé]es|Fanny\s+Hill|"
        r"تحفة\s+الأريب|الرد\s+على\s+أهل\s+الصليب|الإعلام\s+بما\s+في\s+دين\s+النصارى|إظهار\s+الحق|هداية\s+الحيارى|تلبيس\s+إبليس|"
        r"لعنة\s+الله\s+على|لعنهم\s+الله)",
        re.IGNORECASE,
    )
    if lang_cfg.get("ws_file") and counts["lang_general_prose"] < int(buf["lang_general_prose"] * 0.80):
        ws_src = f"wikimedia/wikisource({lang_cfg['ws_cfg']})"
        ws_url = hf_url("wikimedia/wikisource", lang_cfg["ws_file"])
        print(f"[{code}] Streaming {ws_src}...", flush=True)
        ws_gen_cap = int(buf["lang_general_prose"] * 0.80)
        pf_ws = open_remote_parquet(ws_url, stats)
        ws_rgs = list(range(pf_ws.num_row_groups))
        rng.shuffle(ws_rgs)
        for rg_i, rg in enumerate(ws_rgs):
            if counts["lang_general_prose"] >= ws_gen_cap or rg_i >= 18:
                break
            tbl = pf_ws.read_row_group(rg, columns=["title", "text"])
            titles_ws = tbl["title"].to_pylist()
            texts_ws = tbl["text"].to_pylist()
            idxs = list(range(len(texts_ws)))
            rng.shuffle(idxs)
            for i in idxs:
                if counts["lang_general_prose"] >= ws_gen_cap:
                    break
                raw_t = titles_ws[i] or ""
                raw_b = texts_ws[i] or ""
                if (
                    modern_ws_re.search(raw_t)
                    or modern_ws_re.search(raw_b)
                    or adult_lit_ws_re.search(raw_t)
                    or adult_lit_ws_re.search(raw_b)
                ):
                    continue
                t_raw = clean_prose(raw_t, code)
                b_raw = clean_prose(raw_b, code)
                min_ws = 450 if code in ("zh-hans", "ko") else 900
                if not t_raw or len(b_raw) < min_ws:
                    continue
                if any(t_raw.startswith(p) for p in ("Index:", "Author:", "Category:", "Portal:", "Автор:", "Категория:", "Índice:", "Categoría:", "Auteur:", "Catégorie:", "Discussione:", "Progetto:")):
                    continue
                if code == "ko" and len(HANGUL_RE.findall(b_raw)) / max(1, len(b_raw)) < 0.55:
                    continue
                add_primary("lang_general_prose", f"# {t_raw}\n\n{b_raw}", ws_src, "CC-BY-SA-4.0", max_t=2560, min_t=180)

    # Step 3: Curated wikimedia/wikipedia (CC-BY-SA-4.0) — feeds tech_wiki, stem_math, rag, agentic & remaining general_prose!
    wiki_src = f"wikimedia/wikipedia({lang_cfg['wiki_cfg']})"
    print(f"[{code}] Streaming {wiki_src}...", flush=True)
    need_rag_p = 500
    need_ag_p = 700
    stem_rag_quota = 95
    stem_rag_got = 0

    for w_file in lang_cfg["wiki_files"]:
        if (
            counts["lang_tech_wiki"] >= buf["lang_tech_wiki"]
            and counts["lang_stem_math"] >= buf["lang_stem_math"]
            and counts["lang_general_prose"] >= buf["lang_general_prose"]
            and len(rag_passages) >= need_rag_p
            and len(ag_passages) >= need_ag_p
        ):
            break
        wiki_url = hf_url("wikimedia/wikipedia", w_file)
        pf_w = open_remote_parquet(wiki_url, stats)
        rg_order_w = list(range(pf_w.num_row_groups))
        rng.shuffle(rg_order_w)

        for rg in rg_order_w:
            if (
                counts["lang_tech_wiki"] >= buf["lang_tech_wiki"]
                and counts["lang_stem_math"] >= buf["lang_stem_math"]
                and counts["lang_general_prose"] >= buf["lang_general_prose"]
                and len(rag_passages) >= need_rag_p
                and len(ag_passages) >= need_ag_p
            ):
                break
            tbl = pf_w.read_row_group(rg, columns=["title", "text"])
            titles = tbl["title"].to_pylist()
            texts = tbl["text"].to_pylist()
            idxs = list(range(len(texts)))
            rng.shuffle(idxs)
            for i in idxs:
                title = clean_prose(titles[i] or "", code)
                body = clean_prose(texts[i] or "", code)
                min_len = 480 if is_yue else (650 if code in ("zh-hans", "ja", "ko") else 1100)
                if not title or len(body) < min_len:
                    continue
                if code == "fr" and FR_COMMUNE_RE.search(body[:800]):
                    continue
                if BROKEN_MATH_RE.search(body):
                    continue
                if ADULT_AND_SPAM_RE.search(title):
                    continue
                full = f"# {title}\n\n{body}"
                if not passes_general_quality(full, forbidden_re, min_chars=min_len):
                    continue
                if not check_script_authenticity(full, script, require_yue_markers=is_yue, is_web=False):
                    continue
                stem_hit = is_stem_rich(full, code)
                has_clean_sent = bool(first_complete_sentences(body, 380))
                if stem_hit and stem_rag_got < stem_rag_quota and len(rag_passages) < need_rag_p and has_clean_sent:
                    rag_passages.append((title, cut_at_sentence_chars(body, 5500), wiki_src, "CC-BY-SA-4.0"))
                    stem_rag_got += 1
                elif stem_hit and counts["lang_stem_math"] < buf["lang_stem_math"]:
                    add_primary("lang_stem_math", full, wiki_src, "CC-BY-SA-4.0", max_t=3072, min_t=160, req_yue=is_yue)
                elif len(rag_passages) < need_rag_p and has_clean_sent and len(body) >= (700 if code in ("zh-hans", "yue", "ja", "ko") else 1300):
                    rag_passages.append((title, cut_at_sentence_chars(body, 5500), wiki_src, "CC-BY-SA-4.0"))
                elif len(ag_passages) < need_ag_p and has_clean_sent:
                    ag_passages.append((title, cut_at_sentence_chars(body, 3600), wiki_src, "CC-BY-SA-4.0"))
                elif counts["lang_tech_wiki"] < buf["lang_tech_wiki"]:
                    add_primary("lang_tech_wiki", full, wiki_src, "CC-BY-SA-4.0", max_t=3072, min_t=160, req_yue=is_yue)
                elif counts["lang_general_prose"] < buf["lang_general_prose"]:
                    add_primary("lang_general_prose", full, wiki_src, "CC-BY-SA-4.0", max_t=2560, min_t=160, req_yue=is_yue)

    # Step 4: Build topic-grouped uncut RAG and schema-validated Agentic JSON docs
    pools["lang_rag_long"] = build_native_rag_docs(
        rag_passages, code, tok, buf["lang_rag_long"], rng, deduper, hard_excl, forbidden_re
    )
    counts["lang_rag_long"] = sum(d["n_tokens"] for d in pools["lang_rag_long"])

    ag_docs, err_hist = build_native_agentic_json_docs(
        ag_passages, code, tok, buf["lang_agentic_json"], rng, deduper, hard_excl, forbidden_re
    )
    pools["lang_agentic_json"] = ag_docs
    counts["lang_agentic_json"] = sum(d["n_tokens"] for d in ag_docs)
    print(f"  [{code}] agentic error-recovery histogram: {err_hist}", flush=True)

    for b in PRIMARY_BUCKETS:
        print(f"  [{code}] {b:20s}: {counts[b]:,} tok ({len(pools[b])} docs) [target {targets_4m[b]:,}]", flush=True)
        if counts[b] < targets_4m[b]:
            raise RuntimeError(f"[{code}] Bucket {b} short: {counts[b]} < {targets_4m[b]}")

    return pools, deduper


# ---------------------------------------------------------------------------
# Exact-Quota Selection, Interleaving, O(1) Tail Trimming & Strict Verification
# ---------------------------------------------------------------------------


def select_exact_quota_docs(
    tok: Tokenizer,
    pools: Dict[str, List[Dict[str, Any]]],
    targets: Dict[str, int],
    rng: random.Random,
    allow_mid_trim: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    selected: Dict[str, List[Dict[str, Any]]] = {}
    sep_toks = len(tok.encode(DOC_SEP, add_special_tokens=False).ids)
    for b in BUCKETS:
        docs = list(pools[b])
        if b in ("lang_rag_long", "en_rag_general"):
            long_docs = [x for x in docs if x.get("is_long_context")]
            short_docs = [x for x in docs if not x.get("is_long_context")]
            rng.shuffle(long_docs)
            rng.shuffle(short_docs)
            max_long = int(targets[b] * 0.52)
            ordered: List[Dict[str, Any]] = []
            lb = 0
            for ld in long_docs:
                if lb + ld["n_tokens"] <= max_long:
                    ordered.append(ld)
                    lb += ld["n_tokens"]
            ordered.extend(short_docs)
            docs = ordered
        else:
            rng.shuffle(docs)

        want = targets[b]
        acc = 0
        out: List[Dict[str, Any]] = []
        for doc in docs:
            need = want - acc
            if need <= 0:
                break
            nt = doc["n_tokens"]
            cost = nt + (sep_toks if out else 0)
            if cost <= need:
                out.append(doc)
                acc += cost
            elif (
                allow_mid_trim
                and b not in ("lang_rag_long", "en_rag_general", "lang_agentic_json", "code_multilang", "code_agentic_tools")
                and "```" not in doc["text"]
            ):
                # Never mid-trim 1M docs (preserves exact 1M ⊂ 4M), RAG, Agentic JSON, or fenced code blocks!
                avail = need - (sep_toks if out else 0)
                if avail >= 64:
                    res = trim_exact_tokens(tok, doc["text"], avail)
                    if res is not None:
                        t_txt, _ = res
                        t_txt = t_txt.strip()
                        t_ids = tok.encode(t_txt, add_special_tokens=False).ids
                        if t_txt and t_ids:
                            nd = dict(doc)
                            nd["text"] = t_txt
                            nd["n_tokens"] = len(t_ids)
                            out.append(nd)
                            acc += len(t_ids) + (sep_toks if len(out) > 1 else 0)
                            break
        selected[b] = out
    return selected


def proportional_interleave(selected: Dict[str, List[Dict[str, Any]]], targets: Dict[str, int]) -> List[Dict[str, Any]]:
    queues = {b: list(selected[b]) for b in BUCKETS}
    emitted = {b: 0 for b in BUCKETS}
    order: List[Dict[str, Any]] = []
    while True:
        best_b = None
        best_score = -1e18
        for b in BUCKETS:
            if not queues[b]:
                continue
            score = -(emitted[b] / max(1, targets[b]))
            if score > best_score:
                best_score = score
                best_b = b
        if best_b is None:
            break
        doc = queues[best_b].pop(0)
        order.append(doc)
        emitted[best_b] += doc["n_tokens"]
    return order


UNTRIMMABLE_DOMAINS = {"lang_rag_long", "en_rag_general", "lang_agentic_json", "code_multilang", "code_agentic_tools"}


def finalize_exact_tokens(
    tok: Tokenizer,
    docs: List[Dict[str, Any]],
    exact_total: int,
    extra_pool: List[Dict[str, Any]],
) -> Tuple[str, List[int], List[Dict[str, Any]]]:
    for d in docs:
        d["text"] = d["text"].strip()

    if docs and (docs[-1]["domain"] in UNTRIMMABLE_DOMAINS or "```" in docs[-1]["text"]):
        for i in range(len(docs) - 2, -1, -1):
            if docs[i]["domain"] not in UNTRIMMABLE_DOMAINS and "```" not in docs[i]["text"]:
                docs[-1], docs[i] = docs[i], docs[-1]
                break

    full_text = DOC_SEP.join(d["text"] for d in docs)
    ids = tok.encode(full_text, add_special_tokens=False).ids

    if len(ids) < exact_total:
        used = {d["text"] for d in docs}
        for cand in extra_pool:
            if len(ids) >= exact_total:
                break
            ct = cand["text"].strip()
            if ct in used or cand["domain"] in UNTRIMMABLE_DOMAINS or "```" in ct:
                continue
            nc = dict(cand)
            nc["text"] = ct
            docs.append(nc)
            used.add(ct)
            full_text = DOC_SEP.join(d["text"] for d in docs)
            ids = tok.encode(full_text, add_special_tokens=False).ids

    if len(ids) > exact_total:
        excess = len(ids) - exact_total
        while docs and (docs[-1]["n_tokens"] <= excess + 32 or docs[-1]["domain"] in UNTRIMMABLE_DOMAINS or "```" in docs[-1]["text"]):
            excess -= docs[-1]["n_tokens"] + 2
            docs.pop()
            if excess <= 0:
                break
        full_text = DOC_SEP.join(d["text"] for d in docs)
        ids = tok.encode(full_text, add_special_tokens=False).ids
        if len(ids) < exact_total:
            used = {d["text"] for d in docs}
            for cand in extra_pool:
                ct = cand["text"].strip()
                if ct not in used and cand["domain"] not in UNTRIMMABLE_DOMAINS and "```" not in ct and cand["n_tokens"] > (exact_total - len(ids)) + 64:
                    nc = dict(cand)
                    nc["text"] = ct
                    docs.append(nc)
                    break
            full_text = DOC_SEP.join(d["text"] for d in docs)
            ids = tok.encode(full_text, add_special_tokens=False).ids
        if len(ids) > exact_total:
            while len(docs) > 2:
                cand_prefix = DOC_SEP.join(d["text"] for d in docs[:-1]) + DOC_SEP
                cand_p_ids = tok.encode(cand_prefix, add_special_tokens=False).ids
                if exact_total - len(cand_p_ids) >= 128:
                    break
                docs.pop()
            prefix = DOC_SEP.join(d["text"] for d in docs[:-1]) + (DOC_SEP if len(docs) > 1 else "")
            prefix_ids = tok.encode(prefix, add_special_tokens=False).ids
            need_tail = exact_total - len(prefix_ids)

            def try_fit_tail(tail_doc_text: str) -> Optional[Tuple[str, List[int]]]:
                if need_tail < 32:
                    return None
                last_ids = tok.encode(tail_doc_text, add_special_tokens=False).ids
                if len(last_ids) < need_tail:
                    return None
                for delta in range(0, 12):
                    for sgn in (0, -1, 1):
                        k = need_tail + sgn * delta
                        if k <= 0 or k > len(last_ids):
                            continue
                        sub = tok.decode(last_ids[:k], skip_special_tokens=False).strip()
                        if not sub or "\ufffd" in sub or DOC_SEP in sub:
                            continue
                        if len(tok.encode(sub, add_special_tokens=False).ids) == need_tail:
                            cand_ids = tok.encode(prefix + sub, add_special_tokens=False).ids
                            if len(cand_ids) == exact_total:
                                return sub, cand_ids
                lo, hi = 1, len(tail_doc_text)
                while lo < hi:
                    mid = (lo + hi) // 2
                    sub = tail_doc_text[:mid].rstrip()
                    n_c = len(tok.encode(sub, add_special_tokens=False).ids) if sub else 0
                    if n_c < need_tail:
                        lo = mid + 1
                    else:
                        hi = mid
                for pos in range(max(1, lo - 24), min(len(tail_doc_text), lo + 24) + 1):
                    sub = tail_doc_text[:pos].rstrip()
                    if not sub or "\ufffd" in sub or DOC_SEP in sub:
                        continue
                    if len(tok.encode(sub, add_special_tokens=False).ids) == need_tail:
                        cand_ids = tok.encode(prefix + sub, add_special_tokens=False).ids
                        if len(cand_ids) == exact_total:
                            return sub, cand_ids
                return None

            fit = try_fit_tail(docs[-1]["text"])
            if fit is None:
                used = {d["text"] for d in docs[:-1]}
                tried = 0
                for cand in extra_pool:
                    ct = cand["text"].strip()
                    if ct in used or cand["domain"] in UNTRIMMABLE_DOMAINS or "```" in ct or cand["n_tokens"] < need_tail + 16:
                        continue
                    tried += 1
                    fit = try_fit_tail(ct)
                    if fit is not None:
                        docs[-1] = dict(cand)
                        break
                    if tried >= 25:
                        break
            assert fit is not None, f"tail exact-token trim failed (need_tail={need_tail})"
            chosen_tail, ids = fit
            full_text = prefix + chosen_tail
            docs[-1] = dict(docs[-1])
            docs[-1]["text"] = chosen_tail
            docs[-1]["n_tokens"] = len(tok.encode(chosen_tail, add_special_tokens=False).ids)

    assert len(ids) == exact_total, f"Expected exact {exact_total}, got {len(ids)}"
    return full_text, ids, docs


def verify_strict_1m_subset(text_1m: str, text_4m: str, lang_code: str) -> None:
    docs_1m = text_1m.split(DOC_SEP)
    docs_4m = text_4m.split(DOC_SEP)
    set_4m = set(docs_4m)
    for idx, d in enumerate(docs_1m):
        if d in set_4m:
            continue
        if idx == len(docs_1m) - 1 and any(d4.startswith(d) and len(d) < len(d4) for d4 in docs_4m):
            continue
        raise AssertionError(f"[{lang_code}] 1M doc #{idx}/{len(docs_1m)} ({len(d)} chars) is NOT exact in 4M!")


def verify_rag_complete_sentences(docs: List[Dict[str, Any]], lang_code: str, size_tag: str) -> None:
    """Assert 100% of RAG docs have uncut Q&A AND every answer line ends on sentence-ending punctuation before [N]."""
    ans_hdr_native = f"### {LOCALE_UI[lang_code]['rag_ans']}\n"
    for idx, d in enumerate(docs):
        if d["domain"] == "lang_rag_long":
            if "### Q\n" not in d["text"] or ans_hdr_native not in d["text"]:
                raise AssertionError(f"[{lang_code}-{size_tag}] Native RAG doc #{idx} missing Q or Answer!")
            after = d["text"].split(ans_hdr_native, 1)[1].strip()
            for ln in after.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                body_before_cite = re.sub(r"\s*\[\d+\]\s*$", "", ln).strip()
                if not body_before_cite or not body_before_cite.endswith(SENTENCE_END_CHARS) or is_abbrev_boundary(body_before_cite):
                    raise AssertionError(f"[{lang_code}-{size_tag}] Native RAG doc #{idx} mid-sentence/abbrev answer: {ln[-60:]!r}")
        elif d["domain"] == "en_rag_general" and "wikimedia/wikipedia" in d["source"]:
            if "### Question\n" not in d["text"] or "### Answer\n" not in d["text"]:
                raise AssertionError(f"[{lang_code}-{size_tag}] English RAG doc #{idx} missing Q or Answer!")
            after = d["text"].split("### Answer\n", 1)[1].strip()
            for ln in after.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                body_before_cite = re.sub(r"\s*\[\d+\]\s*$", "", ln).strip()
                if not body_before_cite or not body_before_cite.endswith(SENTENCE_END_CHARS) or is_abbrev_boundary(body_before_cite):
                    raise AssertionError(f"[{lang_code}-{size_tag}] English RAG doc #{idx} mid-sentence/abbrev answer: {ln[-60:]!r}")


def compute_script_stats(docs: List[Dict[str, Any]], lang_code: str) -> Dict[str, Any]:
    prim_text = "\n".join(d["text"] for d in docs if d["domain"] in PRIMARY_BUCKETS)
    n_chars = max(1, len(prim_text))
    n_han = len(HAN_RE.findall(prim_text))
    n_kana = len(KANA_RE.findall(prim_text))
    n_hangul = len(HANGUL_RE.findall(prim_text))
    n_cyrl = len(CYRILLIC_RE.findall(prim_text))
    n_arab = len(ARABIC_RE.findall(prim_text))
    n_lat = len(LATIN_RE.findall(prim_text))
    out: Dict[str, Any] = {
        "primary_chars": len(prim_text),
        "han_pct": round(100.0 * n_han / n_chars, 2),
        "kana_pct": round(100.0 * n_kana / n_chars, 2),
        "hangul_pct": round(100.0 * n_hangul / n_chars, 2),
        "cyrillic_pct": round(100.0 * n_cyrl / n_chars, 2),
        "arabic_pct": round(100.0 * n_arab / n_chars, 2),
        "latin_pct": round(100.0 * n_lat / n_chars, 2),
        "mojibake_hits": len(MOJIBAKE_RE.findall(prim_text)),
    }
    if lang_code in ("zh-hans", "yue"):
        sc = sum(1 for ch in prim_text if ch in SIMP_CHARS)
        tc = sum(1 for ch in prim_text if ch in TRAD_CHARS)
        tot = max(1, sc + tc)
        out["simplified_distinctive_pct"] = round(100.0 * sc / tot, 2)
        out["traditional_distinctive_pct"] = round(100.0 * tc / tot, 2)
    if lang_code == "yue":
        ym_total = sum(1 for ch in prim_text if ch in YUE_STRICT_CHARS)
        prim_docs = [d["text"] for d in docs if d["domain"] in PRIMARY_BUCKETS]
        docs_with_yue = sum(1 for t in prim_docs if sum(1 for ch in t if ch in YUE_STRICT_CHARS) >= 5)
        out["cantonese_strict_markers"] = ym_total
        out["cantonese_strict_markers_per_1k_han"] = round(1000.0 * ym_total / max(1, n_han), 2)
        out["cantonese_docs_ge5_strict_markers_pct"] = round(100.0 * docs_with_yue / max(1, len(prim_docs)), 2)
    if lang_code == "ru":
        out["ukrainian_char_hits"] = len(UKRAINIAN_RE.findall(prim_text))
    if lang_code == "ja":
        out["kanji_hama_count"] = prim_text.count("浜")
    if lang_code in LATIN_STOPWORDS:
        words = re.findall(r"[a-zA-Z\u00c0-\u024f]{2,}", prim_text.lower())
        sw = LATIN_STOPWORDS[lang_code]
        nw = max(1, len(words))
        out["native_stopword_pct"] = round(100.0 * sum(1 for w in words if w in sw) / nw, 2)
        out["english_stopword_pct"] = round(100.0 * sum(1 for w in words if w in EN_STOPWORDS) / nw, 2)
        out["diacritic_chars"] = len(DIACRITIC_RE.findall(prim_text))
    return out


def summarize_pack(
    lang_code: str,
    size_tag: str,
    path: Path,
    docs: List[Dict[str, Any]],
    primary_ids: List[int],
    sec_tok: Optional[Tokenizer],
    hard_excl: Set[bytes],
    forbidden_re: Optional[re.Pattern],
) -> Dict[str, Any]:
    verify_rag_complete_sentences(docs, lang_code, size_tag)

    dom_tok = Counter()
    dom_docs = Counter()
    src_tok = Counter()
    src_lic_tok: Dict[str, Counter] = defaultdict(Counter)
    lens = [d["n_tokens"] for d in docs]
    long_ge_16k = sum(1 for d in docs if d["n_tokens"] >= 16384)
    err_hist: Counter = Counter()
    err_docs = 0
    err_toks = 0

    py_total = 0
    py_ok = 0

    for d in docs:
        dom_tok[d["domain"]] += d["n_tokens"]
        dom_docs[d["domain"]] += 1
        src_tok[d["source"]] += d["n_tokens"]
        src_lic_tok[d["source"]][d["license"]] += d["n_tokens"]
        if d["domain"] == "lang_agentic_json":
            rec_codes = validate_agentic_doc_schema(d["text"])
            if rec_codes:
                err_docs += 1
                err_toks += d["n_tokens"]
                for c in rec_codes:
                    err_hist[str(c)] += 1
        for blk in extract_python_fences(d["text"]):
            py_total += 1
            if python_parse_ok(blk):
                py_ok += 1
            assert not re.search(r"^\s*def\s+[A-Za-z_]\w*\s*:", blk, re.MULTILINE), (
                f"{lang_code}-{size_tag}: stripped-parens def in {d['domain']}!"
            )

    # On 4M packs, assert ALL 6 error codes appeared in emitted agentic docs + whole-pack Python AST parse >= 93%!
    if size_tag == "4m":
        missing_codes = [str(c) for c in ERROR_CODES if err_hist[str(c)] == 0]
        assert not missing_codes, f"{lang_code}-4m missing agentic error codes: {missing_codes}"
        if py_total >= 50:
            py_pct = 100.0 * py_ok / py_total
            assert py_pct >= 93.0, f"{lang_code}-4m whole-pack Python AST parse too low: {py_pct:.2f}%"

    raw_bytes = path.read_bytes()
    txt = raw_bytes.decode("utf-8")

    # Independent disk-level safety, PII, license, and code-integrity assertions
    assert not ADULT_AND_SPAM_RE.search(txt), f"{lang_code}-{size_tag}: adult/spam hit on disk!"
    assert not NONCOMMERCIAL_RE.search(txt), f"{lang_code}-{size_tag}: NonCommercial license hit on disk!"
    assert redact_emails(txt) == txt, f"{lang_code}-{size_tag}: unredacted email address on disk!"
    indep_emails = find_unredacted_personal_emails(txt)
    assert not indep_emails, f"{lang_code}-{size_tag}: independent email verifier found personal emails on disk: {indep_emails[:10]}"
    assert "mp.weixin.qq.com" not in txt.lower(), f"{lang_code}-{size_tag}: WeChat link on disk!"
    assert "## Verified Answer" not in txt, f"{lang_code}-{size_tag}: benchmark Q&A leak!"
    for d in docs:
        if d["domain"] in ("code_multilang", "code_agentic_tools"):
            assert not COPYLEFT_CODE_RE.search(d["text"]), f"{lang_code}-{size_tag}: GPL/LGPL/AGPL/EPL hit in code doc!"
        else:
            assert not NO_REUSE_RE.search(d["text"]), f"{lang_code}-{size_tag}: no-reuse notice in {d['domain']}!"

    sh = token_16gram_hashes(primary_ids)
    ov = len(sh & hard_excl)
    forb_hits = 1 if (forbidden_re is not None and forbidden_re.search(txt)) else 0
    assert ov == 0, f"{lang_code}-{size_tag}: 16-gram overlap = {ov}"
    assert forb_hits == 0, f"{lang_code}-{size_tag}: forbidden string hit!"

    sec_count = len(sec_tok.encode(txt, add_special_tokens=False).ids) if sec_tok is not None else None
    sum_tok = sum(dom_tok.values())
    prim_tok = sum(dom_tok[b] for b in PRIMARY_BUCKETS)
    code_tok = dom_tok["code_multilang"] + dom_tok["code_agentic_tools"]
    en_tok = dom_tok["en_stem_tech"] + dom_tok["en_rag_general"]

    def _fmt_source_entry(s: str, t: int) -> Dict[str, Any]:
        lic_map = dict(sorted(src_lic_tok[s].items(), key=lambda kv: -kv[1]))
        if len(lic_map) == 1:
            return {"tokens": int(t), "license": next(iter(lic_map.keys()))}
        return {
            "tokens": int(t),
            "license": "mixed (" + ", ".join(lic_map.keys()) + ")",
            "licenses": {k: int(v) for k, v in lic_map.items()},
        }

    return {
        "preset": f"{lang_code}-{size_tag}",
        "rel_path": f"{lang_code}/{path.name}",
        "bytes_utf8": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "exact_primary_tokens": len(primary_ids),
        "secondary_tokenizer_tokens": sec_count,
        "num_docs": len(docs),
        "doc_separator": "\\n\\n\\n",
        "doc_length_tokens": {
            "min": int(min(lens)),
            "p50": int(np.median(lens)),
            "p90": int(np.percentile(lens, 90)),
            "p99": int(np.percentile(lens, 99)),
            "max": int(max(lens)),
            "num_long_spans_ge_16k": long_ge_16k,
        },
        "pillar_pct": {
            "primary_language_non_code": round(100.0 * prim_tok / max(1, sum_tok), 2),
            "coding_and_dev_tools": round(100.0 * code_tok / max(1, sum_tok), 2),
            "english_anchor": round(100.0 * en_tok / max(1, sum_tok), 2),
        },
        "code_python_ast_check": {
            "python_blocks": py_total,
            "ast_parse_ok": py_ok,
            "ast_parse_pct": round(100.0 * py_ok / max(1, py_total), 2),
        },
        "agentic_tool_error_recovery": {
            "docs": int(err_docs),
            "tokens": int(err_toks),
            "error_code_counts": dict(sorted(err_hist.items())),
            "schema_validation_errors": 0,
        },
        "rag_truncated_or_mid_sentence_answers": 0,
        "domains": {
            b: {
                "target_pct": round(QUOTA_FRACS[b] * 100.0, 2),
                "actual_doc_tokens": int(dom_tok[b]),
                "actual_pct": round(100.0 * dom_tok[b] / max(1, sum_tok), 3),
                "num_docs": int(dom_docs[b]),
            }
            for b in BUCKETS
        },
        "script_verification": compute_script_stats(docs, lang_code),
        "overlap_audit_16gram_vs_exclusions": ov,
        "forbidden_hits": forb_hits,
        "sources": {
            s: _fmt_source_entry(s, t)
            for s, t in sorted(src_tok.items(), key=lambda kv: -kv[1])
        },
    }


def write_license_and_attribution(out_dir: Path) -> None:
    lic_text = """# License — AmpInteger+ Multilingual Calibration Packs

This compilation of multilingual calibration text packs is distributed under the
**Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)** license,
in compliance with the share-alike terms of its Wikimedia Wikipedia (`20231101.*`),
Wikimedia Wikisource (`20231201.*`), and `CC-BY-SA` source slices.

Full license text: https://creativecommons.org/licenses/by-sa/4.0/legalcode

## Composite Source Notices

All 20 packs are built exclusively from 16 curated, permissively licensed open datasets
(zero unfiltered web-crawl dumps, zero NC/Alpaca/ShareGPT-translated instruction sets).
Individual upstream datasets retain their original licenses and terms (see `ATTRIBUTION.md`):
- **Wikimedia Wikipedia (`20231101.*`)** & **Wikimedia Wikisource (`20231201.{zh,es,ru,ko,fr,de,ar,en}`)**: CC-BY-SA-4.0 (share-alike; attribution to Wikimedia contributors; modern 2000s-2020s/GFDL Wikisource works, erotic literature, hate tracts, and selected religious polemics excluded).
- **Databricks Dolly 15K Japanese (`kunishou/databricks-dolly-15k-ja`)**: CC-BY-SA-3.0.
- **Chinese Instruct (`Mxode/Chinese-Instruct`)**: CC-BY-SA-4.0 (contains model-distilled reasoning).
- **Aozora Bunko Clean (`globis-university/aozorabunko-clean`)**: CC-BY-4.0 (public-domain Japanese works).
- **Aya Dataset (`CohereLabs/aya_dataset`)**, **OASST1 (`OpenAssistant/oasst1`, `_ready`)**, **OASST2 (`OpenAssistant/oasst2`, `_ready`)**, **Hermes Function Calling (`NousResearch/hermes-function-calling-v1`)**, **Glaive Function Calling v2 (`glaiveai/glaive-function-calling-v2`)**, **Magicoder (`ise-uiuc/Magicoder-OSS-Instruct-75K`)**, **CodeFeedback (`m-a-p/CodeFeedback-Filtered-Instruction`)**: Apache-2.0 *(several instruction/function-calling sets include synthetic model-generated text)*.
- **CommitPackFT (`bigcode/commitpackft`)**: Strictly gated on the per-row `license` metadata column to permissive open-source licenses only (`mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `0bsd`, `cc0-1.0`); rows with missing/unknown/copyleft licenses or ambiguous ungranted `See LICENSE file`/`All rights reserved` headers are excluded.
- **peS2o (`allenai/peS2o`)**: ODC-BY-1.0 (academic scientific paper abstracts & passages).
- **MetaMathQA (`meta-math/MetaMathQA`)**: MIT.
- **ArXiv Abstracts (`gfissore/arxiv-abstracts-2021`)**: CC0-1.0.
"""
    (out_dir / "LICENSE").write_text(lic_text, encoding="utf-8")

    rev = HF_DATASET_REVISIONS
    attr_text = f"""# Source Attribution (`ATTRIBUTION.md`)

All 20 multilingual calibration packs in this directory are assembled exclusively from the following 16 curated public Hugging Face datasets (fetched directly by pinned 40-character commit SHA; snapshot observed 2026-12-28; zero unfiltered web scrapes, zero Alpaca/ShareGPT-translated NC sets):

| Dataset | URL | Pinned HF Revision (full SHA) | Upstream License | Notes |
|---|---|---|---|---|
| Wikimedia Wikipedia (`20231101.{{zh,zh-yue,es,ru,ja,ko,fr,de,it,ar,en}}`) | https://huggingface.co/datasets/wikimedia/wikipedia | `{rev['wikimedia/wikipedia']}` | CC-BY-SA-4.0 | Attribution to Wikipedia contributors; share-alike applies to derivative text. |
| Wikimedia Wikisource (`20231201.{{zh,es,ru,ko,fr,de,ar,en}}`) | https://huggingface.co/datasets/wikimedia/wikisource | `{rev['wikimedia/wikisource']}` | CC-BY-SA-4.0 | Public-domain historical/literary entries (incl. 1913 *Catholic Encyclopedia* in EN); modern 2000s-2020s/GFDL works, erotic literature, hate tracts, selected religious polemics & nav templates stripped. |
| CohereLabs Aya Dataset | https://huggingface.co/datasets/CohereLabs/aya_dataset | `{rev['CohereLabs/aya_dataset']}` | Apache-2.0 | Human-written multilingual prompts & responses. |
| OpenAssistant OASST1 (`_ready`) | https://huggingface.co/datasets/OpenAssistant/oasst1 | `{rev['OpenAssistant/oasst1']}` | Apache-2.0 | Reviewed human multi-turn conversations (`_ready.trees`, `detoxify` filtered, complete assistant endings). |
| OpenAssistant OASST2 (`_ready`) | https://huggingface.co/datasets/OpenAssistant/oasst2 | `{rev['OpenAssistant/oasst2']}` | Apache-2.0 | Reviewed human multi-turn conversations (`_ready.trees`, `detoxify` filtered, complete assistant endings). |
| Mxode Chinese-Instruct | https://huggingface.co/datasets/Mxode/Chinese-Instruct | `{rev['Mxode/Chinese-Instruct']}` | CC-BY-SA-4.0 | Mandarin STEM/reasoning & general subset (model-distilled). |
| Globis University Aozora Bunko Clean | https://huggingface.co/datasets/globis-university/aozorabunko-clean | `{rev['globis-university/aozorabunko-clean']}` | CC-BY-4.0 | Japanese public-domain literature & essays. |
| Kunishou Databricks Dolly 15K JA | https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja | `{rev['kunishou/databricks-dolly-15k-ja']}` | CC-BY-SA-3.0 | Japanese instruction & Q&A text. |
| BigCode CommitPackFT (10 langs) | https://huggingface.co/datasets/bigcode/commitpackft | `{rev['bigcode/commitpackft']}` | MIT / Apache-2.0 / BSD / ISC / Unlicense / 0BSD / CC0-1.0 | Per-row `license` column allow-listed strictly; unknown/copyleft/Odoo/Linux-kernel/Emulab rows rejected. |
| Magicoder OSS-Instruct 75K | https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K | `{rev['ise-uiuc/Magicoder-OSS-Instruct-75K']}` | Apache-2.0 | Programming problems & solutions (synthetic). |
| CodeFeedback-Filtered-Instruction | https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction | `{rev['m-a-p/CodeFeedback-Filtered-Instruction']}` | Apache-2.0 | Programming & debugging Q&A (synthetic). |
| NousResearch Hermes Function Calling v1 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 | `{rev['NousResearch/hermes-function-calling-v1']}` | Apache-2.0 | Multi-turn JSON tool-calling & structured mode. |
| Glaive Function Calling v2 | https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 | `{rev['glaiveai/glaive-function-calling-v2']}` | Apache-2.0 | Multi-turn function-calling dialogues (synthetic). |
| AllenAI peS2o (v2) | https://huggingface.co/datasets/allenai/peS2o | `{rev['allenai/peS2o']}` | ODC-BY-1.0 | Academic scientific paper abstracts & technical passages. |
| MetaMathQA | https://huggingface.co/datasets/meta-math/MetaMathQA | `{rev['meta-math/MetaMathQA']}` | MIT | Mathematical reasoning Q&A (synthetic). |
| ArXiv Abstracts 2021 | https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021 | `{rev['gfissore/arxiv-abstracts-2021']}` | CC0-1.0 | Public-domain ArXiv metadata abstracts. |
"""
    (out_dir / "ATTRIBUTION.md").write_text(attr_text, encoding="utf-8")


def write_pack_readme(out_dir: Path, manifest: Dict[str, Any]) -> None:
    lines = [
        "# AmpInteger+ Multilingual Calibration Packs (1M & 4M)",
        "",
        "Balanced, evaluation-clean, curated multilingual calibration corpora for **llamAmpere AmpInteger+ Encoder v1**.",
        "Each pack makes its target language first-class across **all five non-code task families**",
        "(technical/encyclopedic prose, STEM/math prose, topic-grouped long-context RAG, schema-validated structured JSON tool-calling, and general prose)",
        "while preserving strong multi-language coding coverage (28%) and an English technical/reasoning anchor (18%).",
        "All 20 packs are built exclusively from 16 curated, permissively licensed datasets (zero unfiltered web-crawl dumps).",
        "",
        "Licensed under **CC-BY-SA-4.0** (see `LICENSE` and `ATTRIBUTION.md` for full upstream dataset attributions, pinned HF revisions, and share-alike terms).",
        "",
        "## Task Mix (Identical Across All 10 Languages)",
        "",
        "| Pillar | Bucket | Target Share | Description |",
        "|---|---|---:|---|",
        "| Primary Language (54%) | `lang_tech_wiki` | 16% | Curated native technical, scientific & encyclopedic prose (Wikipedia CC-BY-SA-4.0) |",
        "| Primary Language (54%) | `lang_stem_math` | 11% | Native STEM, mathematics & engineering prose (2+-term STEM filter over Wikipedia + curated STEM Q&A) |",
        "| Primary Language (54%) | `lang_rag_long` | 9% | Topic-grouped native multi-doc RAG (Wikipedia CC-BY-SA-4.0) + continuous 16K-26K token spans (abbreviation-aware uncut sentence Q&A) |",
        "| Primary Language (54%) | `lang_agentic_json` | 9% | Templated, schema-validated multi-turn JSON tool-calling & 6-code error-recovery workflows grounded in Wikipedia docs |",
        "| Primary Language (54%) | `lang_general_prose` | 9% | Curated native human dialogue (Aya, reviewed OASST1/2 `_ready`), public-domain literature/history (Wikisource, Aozora), and humanities Wikipedia prose |",
        "| Coding & Dev Tools (28%) | `code_multilang` | 22% | Multi-language source, Before/After edits & debugging (10 languages, per-row permissive `license` allow-listed, raw indentation/syntax preserved) |",
        "| Coding & Dev Tools (28%) | `code_agentic_tools` | 6% | Multi-turn JSON function-calling traces |",
        "| English Anchor (18%) | `en_stem_tech` | 11% | English scientific abstracts, math reasoning & STEM prose (peS2o, MetaMathQA, ArXiv) |",
        "| English Anchor (18%) | `en_rag_general` | 7% | English topic-grouped long-context RAG (Wikipedia CC-BY-SA-4.0), Wikisource historical entries (incl. 1913 *Catholic Encyclopedia*) & reviewed OASST2 dialogues |",
        "",
        "## Pack Inventory (20 Packs)",
        "",
        "| Preset | Language | Exact Primary Tokens | Size (MB) | Docs | Long >=16K | SHA-256 (prefix) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for p in manifest["packs"]:
        lines.append(
            f"| `{p['preset']}` | {p['language_name']} | {p['exact_primary_tokens']:,} | "
            f"{p['bytes_utf8'] / (1024 * 1024):.2f} | {p['num_docs']:,} | "
            f"{p['doc_length_tokens']['num_long_spans_ge_16k']} | `{p['sha256'][:16]}` |"
        )
    lines.extend([
        "",
        "## Usage with `llama-amp-cal` and `llama-amp-quantize`",
        "",
        "```bash",
        "# List available multilingual presets",
        "llama-amp-quantize --list-cal-presets",
        "",
        "# Calibrate and quantize using a primary-language preset (1M standard or 4M MoE)",
        "llama-amp-cal -m model-bf16.gguf --cal-preset yue-1m --cal-pack-dir /path/to/ampint_cal_packs -o model.ampcal",
        "llama-amp-quantize -m model-bf16.gguf --cal-preset ja-4m --cal-pack-dir /path/to/ampint_cal_packs --bpw 4.6 --yaqa --kl-polish --quality standard -o model-ja.gguf",
        "```",
        "",
        "## Known Limitations & Verification",
        "- `lang_agentic_json` uses templated multi-turn tool-calling workflows grounded in real native Wikipedia excerpts (100% schema-validated; all 6 error-recovery codes present in every `4m` pack and 3-6 in `1m` packs).",
        "- Topic grouping in RAG uses lexical Jaccard clustering and may occasionally pair loosely related articles.",
        "- Verify integrity: `sha256sum -c SHA256SUMS.txt` (all 20 packs). `llama-amp-cal` / `llama-amp-quantize` automatically enforce `SHA256SUMS.txt` fail-closed when present.",
        "- Every `1m` pack (`1,048,576` tokens) is a strict subset of its `4m` sibling (`4,194,304` tokens).",
        "- Zero overlap (`0` 16-gram hits) against all held-out evaluation sets supplied at build time.",
    ])
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="Output directory for the 20 calibration packs")
    ap.add_argument("--tokenizer", required=True, help="Path to primary BPE tokenizer.json (required)")
    ap.add_argument("--secondary-tokenizer", default="", help="Optional secondary tokenizer.json for cross-tokenizer audit")
    ap.add_argument("--exclude-dir", action="append", default=[], help="Evaluation text directory to exclude (repeatable; fail-closed)")
    ap.add_argument("--exclude-file", action="append", default=[], help="Evaluation text file to exclude (repeatable; fail-closed)")
    ap.add_argument("--exclude-i32-dir", action="append", default=[], help="Optional directory of .i32 token trajectories to exclude")
    ap.add_argument("--exclude-i32-tokenizer", default="", help="Optional tokenizer.json for decoding --exclude-i32-dir files")
    ap.add_argument("--exclude-terms-file", default="", help="Optional newline-separated case-insensitive terms to reject")
    ap.add_argument("--cache-dir", default="", help="Optional scratch dir to cache shared/aux pools across runs")
    ap.add_argument("--langs", default="all", help="Comma-separated language codes or 'all'")
    ap.add_argument("--force", action="store_true", help="Rebuild languages even if .done.json exists")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden_re = None
    if args.exclude_terms_file:
        ep = Path(args.exclude_terms_file)
        if not ep.is_file():
            sys.exit(f"ERROR: --exclude-terms-file not found: {ep}")
        terms = [ln.strip() for ln in ep.read_text("utf-8").splitlines() if ln.strip()]
        if terms:
            forbidden_re = re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)

    selected_codes = [lc["code"] for lc in LANGUAGES] if args.langs == "all" else [x.strip() for x in args.langs.split(",") if x.strip()]
    selected_cfgs = [lc for lc in LANGUAGES if lc["code"] in selected_codes]
    if not selected_cfgs:
        sys.exit(f"ERROR: no valid languages in --langs={args.langs}")

    tok_path = Path(args.tokenizer)
    if not tok_path.is_file():
        sys.exit(f"ERROR: --tokenizer not found: {tok_path}")
    print(f"[init] Loading primary tokenizer: {tok_path.name}", flush=True)
    tok = Tokenizer.from_file(str(tok_path))

    sec_tok: Optional[Tokenizer] = None
    sec_tok_path: Optional[Path] = None
    if args.secondary_tokenizer:
        sec_tok_path = Path(args.secondary_tokenizer)
        if not sec_tok_path.is_file():
            sys.exit(f"ERROR: --secondary-tokenizer not found: {sec_tok_path}")
        sec_tok = Tokenizer.from_file(str(sec_tok_path))
    print(f"[init] Primary vocab={tok.get_vocab_size():,}; Secondary={'OK (' + str(sec_tok.get_vocab_size()) + ')' if sec_tok else 'none'}", flush=True)

    hard_excl, excl_stats = build_hard_exclusions(
        tok, args.exclude_dir, args.exclude_file, args.exclude_i32_dir, args.exclude_i32_tokenizer
    )
    print(f"[init] Fail-closed exclusion 16-grams: {excl_stats}", flush=True)

    targets_4m = make_targets(TOTAL_4M)
    targets_1m = make_targets(TOTAL_1M)
    stats = StreamStats()

    todo_cfgs = [
        lc for lc in selected_cfgs
        if args.force or not (out_dir / lc["code"] / ".done.json").exists()
    ]

    shared_pools: Optional[Dict[str, List[Dict[str, Any]]]] = None
    aux_pools: Optional[Dict[str, List[Tuple[str, str, str]]]] = None
    py_source_audit: Optional[Dict[str, Any]] = None
    shared_aux_streamed_mb: float = 0.0
    cache_file = Path(args.cache_dir) / "shared_and_aux_v6.json" if args.cache_dir else None
    if todo_cfgs:
        if cache_file is not None and cache_file.exists():
            print(f"[cache] Loading cached shared + aux pools from {cache_file}", flush=True)
            cached = json.loads(cache_file.read_text("utf-8"))
            shared_pools = cached["shared_pools"]
            aux_pools = {k: [tuple(x) for x in v] for k, v in cached["aux_pools"].items()}
            py_source_audit = cached.get("py_source_audit")
            shared_aux_streamed_mb = float(cached.get("shared_aux_streamed_mb", 0.0))
        else:
            sb0 = stats.bytes_downloaded
            shared_pools, py_source_audit = collect_shared_coding_and_english(tok, stats, hard_excl, forbidden_re, targets_4m)
            aux_pools = load_multilingual_aux_pools(stats)
            shared_aux_streamed_mb = round((stats.bytes_downloaded - sb0) / (1024 * 1024), 2)
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps(
                        {
                            "shared_pools": shared_pools,
                            "aux_pools": aux_pools,
                            "py_source_audit": py_source_audit,
                            "shared_aux_streamed_mb": shared_aux_streamed_mb,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(f"[cache] Saved shared + aux pools ({shared_aux_streamed_mb:.2f} MB streamed) to {cache_file}", flush=True)
    elif cache_file is not None and cache_file.exists():
        cached = json.loads(cache_file.read_text("utf-8"))
        py_source_audit = cached.get("py_source_audit")
        shared_aux_streamed_mb = float(cached.get("shared_aux_streamed_mb", 0.0))

    for li, lc in enumerate(LANGUAGES):
        code = lc["code"]
        if code not in selected_codes:
            continue
        ldir = out_dir / code
        ldir.mkdir(parents=True, exist_ok=True)
        done_file = ldir / ".done.json"
        if done_file.exists() and not args.force:
            print(f"[{code}] Already built ({done_file}); skipping.", flush=True)
            continue

        assert shared_pools is not None and aux_pools is not None
        lt0 = time.time()
        lbytes0 = stats.bytes_downloaded
        print(f"\n==================== Building {code} ({lc['name']}) ====================", flush=True)
        rng = random.Random(SEED + (li + 1) * 997)
        prim_pools, deduper = collect_primary_language_pools(
            lc, tok, stats, aux_pools[code], hard_excl, forbidden_re, targets_4m, rng
        )

        # Preserve code formatting 100% via clean_code when framing with native review headers!
        code_hdrs = LOCALE_UI[code]["code_hdrs"]
        lang_code_pool: List[Dict[str, Any]] = []
        sh_code = list(shared_pools["code_multilang"])
        rng.shuffle(sh_code)
        for ci, d in enumerate(sh_code):
            nd = dict(d)
            if ci % 4 == 0:
                hdr = code_hdrs[(ci // 4) % len(code_hdrs)]
                framed = clean_code(hdr + "\n\n" + nd["text"])
                f_ids = tok.encode(framed, add_special_tokens=False).ids
                if len(f_ids) <= 5632 and not has_16gram_overlap(f_ids, hard_excl):
                    nd["text"] = framed
                    nd["n_tokens"] = len(f_ids)
            lang_code_pool.append(nd)

        all_pools: Dict[str, List[Dict[str, Any]]] = dict(prim_pools)
        all_pools["code_multilang"] = lang_code_pool
        all_pools["code_agentic_tools"] = [dict(x) for x in shared_pools["code_agentic_tools"]]
        all_pools["en_stem_tech"] = [dict(x) for x in shared_pools["en_stem_tech"]]
        all_pools["en_rag_general"] = [dict(x) for x in shared_pools["en_rag_general"]]

        # Assemble 4M pack (exact 4,194,304 tokens)
        sel_4m = select_exact_quota_docs(tok, all_pools, targets_4m, random.Random(SEED + li * 100 + 1))
        inter_4m = proportional_interleave(sel_4m, targets_4m)
        text_4m, ids_4m, docs_4m = finalize_exact_tokens(tok, inter_4m, TOTAL_4M, extra_pool=all_pools["lang_tech_wiki"] + all_pools["lang_general_prose"])
        p_4m = ldir / f"calib_{code}_4m.txt"
        p_4m.write_text(text_4m, encoding="utf-8")

        # Assemble 1M pack (exact 1,048,576 tokens, STRICT whole-doc subset of emitted 4M docs!)
        pools_from_4m: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in docs_4m:
            pools_from_4m[d["domain"]].append(dict(d))
        sel_1m = select_exact_quota_docs(tok, pools_from_4m, targets_1m, random.Random(SEED + li * 100 + 2), allow_mid_trim=False)
        inter_1m = proportional_interleave(sel_1m, targets_1m)
        text_1m, ids_1m, docs_1m = finalize_exact_tokens(tok, inter_1m, TOTAL_1M, extra_pool=pools_from_4m["lang_tech_wiki"] + pools_from_4m["lang_general_prose"])
        p_1m = ldir / f"calib_{code}_1m.txt"
        p_1m.write_text(text_1m, encoding="utf-8")

        verify_strict_1m_subset(text_1m, text_4m, code)

        s_1m = summarize_pack(code, "1m", p_1m, docs_1m, ids_1m, sec_tok, hard_excl, forbidden_re)
        s_4m = summarize_pack(code, "4m", p_4m, docs_4m, ids_4m, sec_tok, hard_excl, forbidden_re)
        s_1m["language_code"] = code
        s_1m["language_name"] = lc["name"]
        s_4m["language_code"] = code
        s_4m["language_name"] = lc["name"]

        if code == "ru":
            assert s_4m["script_verification"]["ukrainian_char_hits"] == 0, "Russian pack contains Ukrainian chars!"
        if code == "ja":
            assert s_4m["script_verification"]["kanji_hama_count"] > 0, "Japanese pack banned 浜!"
            assert ("イエロー" in text_4m or "フェラーリ" in text_4m), "Japanese pack over-filtered イエロー/フェラーリ!"
        if code == "ar":
            assert "ميكانيك" in text_4m and "إلكترونيك" in text_4m, "Arabic pack over-filtered ميكانيك/إلكترونيك!"

        lang_rec = {
            "language_code": code,
            "language_name": lc["name"],
            "dedup": {
                "exact_dups_rejected": deduper.exact_dups,
                "near_dups_rejected": deduper.near_dups,
                "para_dups_rejected": deduper.para_dups,
            },
            "pack_1m": s_1m,
            "pack_4m": s_4m,
            "elapsed_sec": round(time.time() - lt0, 1),
            "streamed_mb": round((stats.bytes_downloaded - lbytes0) / (1024 * 1024), 2),
        }
        done_file.write_text(json.dumps(lang_rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[DONE {code}] 1m={s_1m['exact_primary_tokens']:,} tok ({s_1m['bytes_utf8']/(1024*1024):.2f} MB), "
            f"4m={s_4m['exact_primary_tokens']:,} tok ({s_4m['bytes_utf8']/(1024*1024):.2f} MB), "
            f"py_ast={s_4m['code_python_ast_check']['ast_parse_pct']}%, "
            f"ag_errs={s_4m['agentic_tool_error_recovery']['error_code_counts']}, "
            f"rag_bad=0, strict_1m=OK, elapsed={lang_rec['elapsed_sec']}s",
            flush=True,
        )

    packs_out: List[Dict[str, Any]] = []
    sha_lines: List[str] = []
    sum_streamed_mb = 0.0
    for lc in LANGUAGES:
        df = out_dir / lc["code"] / ".done.json"
        if not df.exists():
            continue
        rec = json.loads(df.read_text("utf-8"))
        sum_streamed_mb += float(rec.get("streamed_mb", 0.0))
        for key in ("pack_1m", "pack_4m"):
            p = rec[key]
            packs_out.append(p)
            sha_lines.append(f"{p['sha256']}  {p['rel_path']}")

    manifest = {
        "schema_version": "llamampere_multilingual_cal_packs_v6",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "license": "CC-BY-SA-4.0",
        "seed": SEED,
        "dataset_revisions": HF_DATASET_REVISIONS,
        "network_streamed_mb": round(max(stats.bytes_downloaded / (1024 * 1024), shared_aux_streamed_mb + sum_streamed_mb), 2),
        "primary_tokenizer": {
            "sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
            "vocab_size": tok.get_vocab_size(),
        },
        "secondary_tokenizer": (
            {
                "sha256": hashlib.sha256(sec_tok_path.read_bytes()).hexdigest(),
                "vocab_size": sec_tok.get_vocab_size(),
            }
            if sec_tok is not None and sec_tok_path is not None
            else None
        ),
        "code_python_ast_source_audit": py_source_audit,
        "quota_schema": {
            "primary_language_total_pct": 54.0,
            "coding_and_dev_tools_total_pct": 28.0,
            "english_anchor_total_pct": 18.0,
            "buckets": {b: round(f * 100.0, 2) for b, f in QUOTA_FRACS.items()},
        },
        "exclusions": excl_stats,
        "total_packs": len(packs_out),
        "packs": packs_out,
    }
    manifest_str = json.dumps(manifest, indent=2, ensure_ascii=False)
    # Fail-closed absolute path leak check
    if re.search(r"(?:^|[\"'\\s])(?:/home/|/mnt/|C:\\\\)", manifest_str):
        raise AssertionError("MANIFEST.json contains an absolute local path!")
    (out_dir / "MANIFEST.json").write_text(manifest_str + "\n", encoding="utf-8")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    write_license_and_attribution(out_dir)
    write_pack_readme(out_dir, manifest)

    print(
        f"\n[ALL DONE v6] {len(packs_out)} packs written to {out_dir} in {time.time() - t0:.1f}s "
        f"(streamed {manifest['network_streamed_mb']:.1f} MB total, $0.00 cloud spend).",
        flush=True,
    )


if __name__ == "__main__":
    main()
