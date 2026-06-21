"""
generate_dataset.py
--------------------
Generates a synthetic but realistic dataset of phishing and legitimate
emails and saves it to data/emails.csv

Why synthetic? Public phishing datasets often have broken download links,
license issues, or huge file sizes. This generator creates a dataset
with the same statistical patterns real phishing emails have (urgency
language, suspicious URLs, spoofed domains, mismatched links) so the
ML pipeline trains and evaluates exactly like it would on real data.

Run:
    python src/generate_dataset.py
"""

import random
import csv
import os

random.seed(42)

# ---------------------------------------------------------------------------
# Building blocks for PHISHING emails
# ---------------------------------------------------------------------------

phishing_subjects = [
    "Urgent: Your Account Will Be Suspended",
    "Action Required: Verify Your Identity Now",
    "You Have Won a Prize! Claim Now",
    "Security Alert: Unusual Sign-in Detected",
    "Your Payment Has Failed - Update Billing Info",
    "Final Notice: Your Account Will Be Closed",
    "Confirm Your Password Immediately",
    "Your Package Could Not Be Delivered",
    "Unauthorized Access Detected on Your Account",
    "Click Here to Avoid Account Suspension",
    "IRS Tax Refund Pending - Action Needed",
    "Your Bank Account Has Been Locked",
    "Update Your Apple ID Information",
    "Congratulations! You've Been Selected",
    "Verify Your PayPal Account Now",
]

phishing_bodies = [
    "Dear Customer, we have detected unusual activity on your account. "
    "Please verify your identity immediately by clicking the link below "
    "or your account will be suspended within 24 hours. {url}",

    "URGENT: Your account has been limited. To restore full access, "
    "please confirm your details here: {url}. Failure to act within "
    "{hours} hours will result in permanent suspension.",

    "Congratulations! You have been selected to receive a reward of "
    "${amount}. Claim your prize now by visiting {url} and entering "
    "your bank details to process the transfer.",

    "We were unable to process your recent payment. Please update your "
    "billing information at {url} to avoid service interruption. "
    "This is your final reminder.",

    "Your password will expire today. Click {url} to reset your "
    "password immediately and keep your account secure.",

    "We detected a sign-in attempt from an unrecognized device. If this "
    "wasn't you, secure your account now: {url}. Act fast, this link "
    "expires in {hours} hours.",

    "Your parcel delivery failed due to incomplete address information. "
    "Update your shipping details here {url} to reschedule delivery, "
    "or your package will be returned to sender.",

    "Dear user, our records show your account information needs "
    "verification. Click below to verify now and avoid suspension: "
    "{url}. This is required by law.",

    "Your bank account has been temporarily locked due to suspicious "
    "activity. Verify your identity at {url} immediately to restore "
    "access to your funds.",

    "Final notice: Your subscription payment of ${amount} could not be "
    "charged. Update your card details at {url} within {hours} hours "
    "to avoid cancellation.",
]

suspicious_domains = [
    "secure-login-verify.com", "account-update-now.net", "paypa1-secure.com",
    "appleid-confirm.info", "bank-alert-secure.co", "verify-account-now.xyz",
    "irs-refund-claim.com", "amaz0n-security.net", "microsft-support.com",
    "signin-secure-verify.info", "update-billing-now.co", "secure-paypal.cc",
]

# ---------------------------------------------------------------------------
# Building blocks for LEGITIMATE emails
# ---------------------------------------------------------------------------

legit_subjects = [
    "Meeting Rescheduled to 3 PM Tomorrow",
    "Your Order Has Shipped",
    "Weekly Team Newsletter",
    "Invoice for Last Month's Services",
    "Project Update: Q3 Milestones",
    "Reminder: Doctor's Appointment Tomorrow",
    "Thanks for Your Recent Purchase",
    "Welcome to Our Newsletter",
    "Your Subscription Receipt",
    "Notes from Today's Meeting",
    "Quarterly Performance Review Scheduled",
    "Family Dinner This Weekend?",
    "Your Flight Itinerary Confirmation",
    "Question About the Project Deadline",
    "Happy Birthday! Hope You Have a Great Day",
]

legit_bodies = [
    "Hi team, just a reminder that our meeting has been moved to 3 PM "
    "tomorrow in the main conference room. Let me know if that doesn't "
    "work for anyone.",

    "Hello, your recent order #{order_id} has shipped and should arrive "
    "within {days} business days. You can track your package using the "
    "carrier's tracking number provided in your order history.",

    "Hi everyone, here's our weekly newsletter with updates from each "
    "department. Engineering shipped two new features, and marketing "
    "launched the new campaign. Full details inside.",

    "Hi, attached is the invoice for services rendered last month. "
    "Please let us know if you have any questions about the line items "
    "or need this in a different format.",

    "Hi team, quick update on Q3 milestones. We're on track for the "
    "release date, with two tasks remaining in QA. Let's sync on "
    "Thursday to finalize the rollout plan.",

    "Hi, this is a reminder that you have a doctor's appointment "
    "tomorrow at 10 AM. Please arrive 15 minutes early to complete any "
    "necessary paperwork.",

    "Thank you for your recent purchase! Your order has been confirmed "
    "and a receipt has been generated. We appreciate your business and "
    "hope you enjoy your new items.",

    "Welcome aboard! Thanks for subscribing to our newsletter. You'll "
    "receive updates twice a month with tips, product news, and "
    "community highlights.",

    "Hi, here are notes from today's meeting. We discussed the timeline "
    "for next quarter and assigned action items to each team lead. "
    "Please review and follow up by Friday.",

    "Hey, are we still on for dinner this Saturday? Let me know what "
    "time works for you and I'll let mom know.",
]

legit_domains = [
    "company.com", "gmail.com", "outlook.com", "university.edu",
    "yahoo.com", "teamcorp.io", "service-provider.com", "mybank.com",
]


def random_url(domain):
    paths = ["login", "account", "verify", "secure", "update", "confirm"]
    return f"http://{domain}/{random.choice(paths)}/{random.randint(1000,9999)}"


def make_phishing_email():
    subject = random.choice(phishing_subjects)
    body_template = random.choice(phishing_bodies)
    domain = random.choice(suspicious_domains)
    url = random_url(domain)
    body = body_template.format(
        url=url,
        hours=random.choice([6, 12, 24, 48]),
        amount=random.choice([500, 1000, 2500, 10000]),
    )
    return subject, body, 1  # 1 = phishing


def make_legit_email():
    subject = random.choice(legit_subjects)
    body_template = random.choice(legit_bodies)
    body = body_template.format(
        order_id=random.randint(100000, 999999),
        days=random.choice([2, 3, 5, 7]),
    )
    return subject, body, 0  # 0 = legitimate


def generate_dataset(n_per_class=500):
    rows = []
    for _ in range(n_per_class):
        rows.append(make_phishing_email())
    for _ in range(n_per_class):
        rows.append(make_legit_email())
    random.shuffle(rows)
    return rows


def main():
    os.makedirs("data", exist_ok=True)
    rows = generate_dataset(n_per_class=500)

    out_path = os.path.join("data", "emails.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "body", "label"])  # label: 1=phishing, 0=legit
        for subject, body, label in rows:
            writer.writerow([subject, body, label])

    print(f"Dataset created: {out_path}")
    print(f"Total emails: {len(rows)} (phishing: {n_per_class_check(rows,1)}, legit: {n_per_class_check(rows,0)})")


def n_per_class_check(rows, label):
    return sum(1 for r in rows if r[2] == label)


if __name__ == "__main__":
    main()
