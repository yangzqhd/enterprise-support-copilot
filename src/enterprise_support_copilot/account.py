"""Mock account tool: stands in for real account APIs and returns the signed-in customer's record only (fake data).
Questions about other people's accounts never reach it; the router sends them to out_of_domain."""
import json

MOCK_ACCOUNT = {
    "note": "mock data for a demo customer",
    "as_of": "2026-12-01",
    "plans": [{"site": "mysweetcakes.com", "plan": "Business VIP", "price": "$39/month, billed monthly",
               "status": "active", "next_renewal": "2026-12-28", "auto_renew": True,
               "upgraded": {"from": "Free", "to": "Business VIP", "date": "2026-03-04", "payment": "succeeded"}}],
    "payment_method": {"type": "Visa", "last4": "4242", "expires": "2026-09", "status": "expired"},
    "charges": [
        {"date": "2026-11-30", "amount": "$27.00", "description": "Google Workspace, 3 mailboxes, monthly", "status": "succeeded", "invoice": "INV-20261130-A"},
        {"date": "2026-11-30", "amount": "$27.00", "description": "Google Workspace, 3 mailboxes, monthly", "status": "succeeded", "invoice": "INV-20261130-B", "flag": "possible duplicate of INV-20261130-A"},
        {"date": "2026-11-28", "amount": "$39.00", "description": "Business VIP plan, monthly", "status": "failed", "reason": "card expired"},
        {"date": "2026-03-04", "amount": "$39.00", "description": "Business VIP plan, monthly", "status": "succeeded", "invoice": "INV-20260304"},
    ],
    "refunds": [{"requested": "2026-11-24", "amount": "$16.00", "for": "Blog add-on (cancelled 2026-11-24)",
                 "status": "processing", "expected_by": "2026-12-05"}],
    "domains": [{"name": "mysweetcakes.com", "expires": "2027-01-15", "auto_renew": True, "last_renewed": "2026-01-15"}],
    "business_email": {"provider": "Google Workspace",
                       "mailboxes": ["hello@mysweetcakes.com", "orders@mysweetcakes.com", "anna@mysweetcakes.com"]},
    "store_orders": [
        {"order": "10234", "placed": "2026-11-20", "status": "fulfilled", "shipped": "2026-11-21", "carrier": "USPS",
         "tracking": "9400 1000 0000 0000 0000 00", "delivery": "delivered 2026-11-25"},
        {"order": "5521", "placed": "2026-11-29", "status": "not fulfilled", "shipped": None},
    ],
    "wix_payments_payouts": {"pending_balance": "$412.80", "next_payout": {"amount": "$412.80", "date": "2026-12-03"},
                             "last_payout": {"amount": "$230.15", "date": "2026-11-26"}},
}


def mock_account_tool(question: str) -> str:
    return json.dumps(MOCK_ACCOUNT, indent=1)
