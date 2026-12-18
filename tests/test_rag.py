import pytest

from factory_safety.core.interfaces import RuleRetriever
from factory_safety.llm.rag import BM25RuleRetriever, chunk_markdown, tokenize


@pytest.fixture(scope="module")
def retriever():
    return BM25RuleRetriever()


def test_is_rule_retriever(retriever):
    assert isinstance(retriever, RuleRetriever)
    assert len(retriever.chunks) >= 8


@pytest.mark.parametrize(
    "query,expected",
    [
        ("没戴安全帽怎么处理", "安全帽佩戴"),
        ("闯入危险区域", "危险区域"),
        ("一氧化碳超标", "环境监测"),
        ("粉尘浓度超过多少要停止作业", "环境监测"),
        ("叉车限速多少", "叉车"),
        ("未穿反光衣", "反光衣"),
        ("迟到几次会被约谈", "考勤"),
        ("发生火灾怎么办", "事故应急"),
    ],
)
def test_top1_section(retriever, query, expected):
    results = retriever.search(query, k=3)
    assert results and expected in results[0][0]
    assert all(isinstance(t, str) and isinstance(x, str) for t, x in results)


def test_k_and_no_match(retriever):
    assert len(retriever.search("安全", k=2)) == 2
    assert retriever.search("zzqqxx") == []
    assert retriever.search("") == []


def test_relative_path_resolves_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert BM25RuleRetriever("knowledge/safety_rules.md").chunks


def test_tokenize_mixed():
    toks = tokenize("CO浓度 50 PPM")
    assert {"co", "50", "ppm", "浓", "度", "浓度"} <= set(toks)


def test_chunking_heading_path_and_clause_split():
    md = "# 规程\n\n## 第一章\n\n### 一节\n\n1.1 甲甲甲甲。\n\n1.2 乙乙乙乙。\n\n1.3 丙丙丙丙。\n\n## 第二章\n\n短。\n"
    chunks = chunk_markdown(md, max_chars=14)
    titles = [t for t, _ in chunks]
    assert titles[0] == "第一章 > 一节"
    assert len([t for t in titles if t == "第一章 > 一节"]) >= 2  # split by clauses
    assert ("第二章", "短。") in chunks
    joined = "".join(x for t, x in chunks if t == "第一章 > 一节")
    assert "1.1" in joined and "1.3" in joined
