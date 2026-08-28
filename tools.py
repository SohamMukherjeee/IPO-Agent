from langchain_core.tools import tool


IPO_DATA={
        "abc": {
        "company": "ABC Technologies",
        "price_band": "₹950 - ₹1,000",
        "lot_size": 15,
        "open_date": "2026-09-01",
        "close_date": "2026-09-03",
        "listing_date": "2026-09-08",
    },
    "xyz": {
        "company": "XYZ Finance",
        "price_band": "₹420 - ₹450",
        "lot_size": 30,
        "open_date": "2026-09-05",
        "close_date": "2026-09-07",
        "listing_date": "2026-09-12",
    },
}
@tool
def get_ipo_details(company:str):
    """Get basic IPO details for a company."""

    company = company.lower()

    if company not in IPO_DATA:
        return {
            "error": f"No IPO information found for {company}"
        }
    return IPO_DATA[company]

# Test the tool
# if __name__ == "__main__":
#     result = get_ipo_details.invoke({
#         "company": "ABC"
#     })

#     print(result)