import datetime
import json
import random
from pathlib import Path

random.seed(42)
OUT = Path(__file__).parent / "data"

VENDORS = ["Acme Supplies Ltd", "Blue River Cafe", "Northwind Traders", "Karachi Paper Mills",
           "Greenleaf Grocers", "Atlas Hardware", "Orbit Telecom", "Lahore Textiles Co",
           "Sunrise Bakery", "Pixel Print Shop", "Metro Fuel Station", "Harbor Office Goods",
           "Crescent Pharmacy", "Summit IT Services", "Riverside Dental", "Golden Spoon Diner"]
CUR_SHOW = {"USD": ["$", "USD ", "US$"], "EUR": ["€", "EUR "], "GBP": ["£", "GBP "], "PKR": ["Rs. ", "PKR "]}
# unambiguous date formats only (no dd/mm vs mm/dd guessing)
DATE_FMTS = ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y", "%d-%b-%Y", "%b %d %Y"]


def row():
    cur = random.choice(list(CUR_SHOW))
    d = datetime.date(2022, 1, 1) + datetime.timedelta(days=random.randint(0, 1400))
    j = {"vendor": random.choice(VENDORS),
         "invoice_number": random.choice(["INV-", "#", "R", "BILL/", ""]) + str(random.randint(1000, 999999)),
         "date": d.isoformat(),
         "currency": cur,
         "total": round(random.uniform(1, 250000 if cur == "PKR" else 5000), 2)}
    ds = d.strftime(random.choice(DATE_FMTS))
    amt = random.choice(CUR_SHOW[cur]) + (f"{j['total']:,.2f}" if random.random() < 0.5 else f"{j['total']:.2f}")
    sub = round(j["total"] / 1.1, 2)
    v, n = j["vendor"], j["invoice_number"]
    t = random.randrange(4)
    if t == 0:
        text = f"{v.upper()}\nINVOICE\nInvoice No: {n}\nDate: {ds}\nSubtotal: {sub:.2f}\nTax: 10%\nTOTAL DUE: {amt}"
    elif t == 1:
        text = f"Hi,\nPlease find attached invoice {n} from {v} dated {ds}. The amount of {amt} is due within 30 days.\nThanks,\nAccounts"
    elif t == 2:
        text = f"{v} | receipt {n} | {ds} | total {amt} | thank you!"
    else:
        text = f"  {v}\n\nRcpt   #:{n}\n  dt : {ds}\n ITEMS....  2\nsub tot   {sub:.2f}\n\nT0TAL     {amt}\n*** CUSTOMER COPY ***"
    return {"text": text, "json": j}


def check(r):
    t, j = r["text"], r["json"]
    assert j["vendor"].lower() in t.lower() and j["invoice_number"] in t
    assert f"{j['total']:.2f}" in t.replace(",", "")
    assert j["currency"] in CUR_SHOW and len(j["date"]) == 10


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, n in [("train", 500), ("test", 50)]:
        rows = [row() for _ in range(n)]
        for r in rows:
            check(r)
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        assert len((OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()) == n
        print(name, n, "rows")
    print(rows[0]["text"], "\n->", rows[0]["json"])
