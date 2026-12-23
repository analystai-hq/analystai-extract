"""The SEC benchmark's answer key must read a statement page correctly, or leave the row out."""

from __future__ import annotations

from benchmarks.sec_pages import parse_statement


def test_reads_rows_signs_and_years() -> None:
    page = "Years ended December 31\n(Millions)\n2018\n \n2017\nNet income\n$\n5,363\n$\n4,869\nPension\ncontributions\n(370)\n(967)\nBroken row\n12\nTax\n-\n7"
    assert parse_statement(page) == (
        ("2018", "2017"),
        [("Net income", "5,363", "4,869"), ("Pension contributions", "(370)", "(967)"), ("Tax", "-", "7")],
    )


def test_page_without_clear_years_is_not_used() -> None:
    assert parse_statement("Risk factors\nIn 2018 we grew.\nRevenue\n5\n6") is None
