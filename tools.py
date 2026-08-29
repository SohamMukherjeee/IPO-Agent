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

GMP_DATA = {
    "abc": 180,
    "xyz": 75
}
SUBSCRIPTION_DATA = {
    "abc": {
        "qib": 12.4,
        "nii": 18.7,
        "retail": 8.6,
        "employee": 3.2,
        "total": 11.9
    },
    "xyz": {
        "qib": 6.8,
        "nii": 9.5,
        "retail": 5.2,
        "employee": 2.1,
        "total": 6.7
    }
}

FINANCIAL_DATA = {
    "abc": {
        "revenue": 1250,
        "revenue_growth": 28.5,
        "profit": 185,
        "profit_growth": 32.1,
        "eps": 24.5,
        "pe_ratio": 40.8,
        "debt_to_equity": 0.32,
        "roe": 18.7
    },

    "xyz": {
        "revenue": 980,
        "revenue_growth": 17.2,
        "profit": 120,
        "profit_growth": 14.8,
        "eps": 18.2,
        "pe_ratio": 32.5,
        "debt_to_equity": 0.51,
        "roe": 15.4
    }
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

@tool
def get_gmp(company:str):
    """Get the GMP for a company's IPO."""
    company=company.lower()
    if company not in GMP_DATA:
        return {
            "error": f"No GMP information found for {company}"
        }
    return GMP_DATA[company]

@tool
def get_subscription_details(company:str):
    """Get subscription details for a company's IPO."""
    company=company.lower()
    if company not in SUBSCRIPTION_DATA:
        return {
            "error": f"No subscription information found for {company}"
        }
    return SUBSCRIPTION_DATA[company]

@tool
def get_financial_details(company:str):
    """Get financial details for a company's IPO."""
    company=company.lower()
    if company not in FINANCIAL_DATA:
        return {
            "error": f"No financial information found for {company}"
        }
    return FINANCIAL_DATA[company]


# Test the tool
# if __name__ == "__main__":
#     result = get_ipo_details.invoke({
#         "company": "ABC"
#     })

#     print(result)