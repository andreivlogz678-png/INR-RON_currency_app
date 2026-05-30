import argparse
import csv
from pathlib import Path

import requests
from bs4 import BeautifulSoup


URL = "https://www.cursbnr.ro/curs-valutar-bnr"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0 Safari/537.36"
)


def fetch_currency_table(currency: str, data_start: str) -> str:
    payload = {
        "currency": currency,
        "dataStart": data_start,
    }
    headers = {
        "User-Agent": USER_AGENT,
    }

    response = requests.post(URL, data=payload, headers=headers, timeout=30)
    response.raise_for_status()
    return response.text


def parse_currency_table(html: str) -> tuple[list[str], list[list[str]]]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="table-currencies")
    if table is None:
        raise ValueError('Nu am gasit tabelul <table id="table-currencies"> in raspuns.')

    thead = table.find("thead")
    if thead is None:
        raise ValueError("Tabelul nu contine <thead> pentru header.")

    headers = [cell.get_text(strip=True) for cell in thead.find_all("th")]
    if not headers:
        raise ValueError("Nu am gasit coloane in <thead>.")

    rows = []
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if cells:
            rows.append(cells)

    if not rows:
        raise ValueError("Nu am gasit randuri cu date in tabel.")

    return headers, rows


def save_csv(headers: list[str], rows: list[list[str]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarca tabelul BNR pentru o valuta si il salveaza in CSV."
    )
    parser.add_argument("--currency", default="INR", help="Cod valuta, implicit INR.")
    parser.add_argument(
        "--data-start",
        default="22/02/2020",
        help="Data de start in format zz/ll/aaaa, implicit 22/02/2020.",
    )
    parser.add_argument(
        "--output",
        default="bnr_inr.csv",
        help="Fisierul CSV de iesire, implicit bnr_inr.csv.",
    )
    args = parser.parse_args()

    try:
        html = fetch_currency_table(args.currency, args.data_start)
        headers, rows = parse_currency_table(html)
        save_csv(headers, rows, Path(args.output))
    except requests.RequestException as exc:
        raise SystemExit(f"Eroare HTTP la descarcarea datelor: {exc}") from exc
    except ValueError as exc:
        raise SystemExit(f"Eroare la parsarea tabelului: {exc}") from exc

    print(f"Am salvat {len(rows)} randuri in {args.output}.")


if __name__ == "__main__":
    main()
