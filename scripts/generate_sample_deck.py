"""Generate a realistic 10-slide startup pitch deck PDF in sample_data/sample_pitch_deck.pdf."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas


SLIDES = [
    (
        "AgroGrid — Smart Mandi & Cold-Chain OS",
        [
            "Seed Pitch Deck | December 2026 | Jaipur & Bengaluru",
            "Connecting Farmer Producer Organizations (FPOs) directly to institutional buyers & cold-storage hubs.",
            "Tagline: Cutting post-harvest wastage by 40% across Tier-2/3 agricultural corridors.",
            "Contact: founders@agrogrid.in | Raising $750K Seed Round",
        ],
    ),
    (
        "The Problem: $14B Annual Post-Harvest Wastage",
        [
            "32% of perishable produce in Rajasthan and MP spoils before reaching wholesale mandis.",
            "Smallholder FPOs lose 18-24% margin to 4+ opaque middlemen and fragmented logistics.",
            "Cold-storage utilization sits below 58% due to zero real-time capacity visibility.",
            "Buyers face inconsistent grading, delayed settlement cycles (14+ days), and quality disputes.",
        ],
    ),
    (
        "Solution: Full-Stack Agri-Supply & Quality Intelligence",
        [
            "AI Vision Grading App: Instant smartphone moisture and defect scoring at farm-gate.",
            "Dynamic Cold-Chain Routing: Books idle reefer trucks and micro-cold storage slots in real time.",
            "Escrow Instant Payouts: T+1 UPI/bank settlement triggered upon digital warehouse receipt.",
            "Live Traceability Dashboard for FMCG processors, quick-commerce chains, and exporters.",
        ],
    ),
    (
        "Market Opportunity: TAM, SAM & SOM",
        [
            "TAM: $48B Indian B2B perishable agri-commerce & cold-chain logistics market (13.4% CAGR).",
            "SAM: $6.2B organized B2B horticulture & spice procurement across North and West India.",
            "SOM: $320M serviceable target across 1,800 active FPOs and 240 regional processors in 3 years.",
            "Tailwind: 10,000+ government-backed FPOs digitizing procurement under ONDC Agri.",
        ],
    ),
    (
        "Go-To-Market (GTM) & Distribution Channels",
        [
            "Cluster-led onboarding via state FPO federations in Rajasthan (Sumerpur, Kota, Sikar) and MP.",
            "Anchor buyer pull: Onboarded 9 mid-market food processors who mandate AgroGrid grading.",
            "Cold-storage partner network earns 12% higher occupancy through automated slot filling.",
            "Field agronomist pods convert 1 cluster of 8 FPOs in under 21 days.",
        ],
    ),
    (
        "Traction & Pilot Validation",
        [
            "Current Revenue: $18,000 MRR ($216,000 annualized ARR) across 42 active FPOs and 14 buyers.",
            "Growth Rate: 22% MoM GMV growth over the last 5 consecutive months.",
            "Processed 3,400+ metric tons of cumin, pomegranate, and potato with <1.8% rejection rate.",
            "Average payout cycle reduced from 14 days to 28 hours.",
        ],
    ),
    (
        "Business Model & Revenue Streams",
        [
            "Transaction Take-Rate: 3.5% marketplace & logistics orchestration fee on GMV.",
            "SaaS Grading & Traceability Subscription: $120/month per institutional buyer hub.",
            "Cold-Chain Financing Referral: 0.75% origination fee on working-capital invoices via NBFC partners.",
            "Blended Gross Margin: 74% across SaaS and platform take-rate revenue.",
        ],
    ),
    (
        "Unit Economics & Financial Projections",
        [
            "Customer Acquisition Cost (CAC): $420 per onboarded FPO/buyer cluster.",
            "Lifetime Value (LTV): $4,800 over 30 months (LTV:CAC ratio of 11.4x; payback in 4.2 months).",
            "Monthly Net Burn: $28,000/month with $190,000 current cash reserves (~6.8 months runway).",
            "Projected ARR: $1.1M ARR within 18 months post-seed at 160 active clusters.",
        ],
    ),
    (
        "Founding Team & Advisors",
        [
            "Rohan Rathore (CEO): Ex-Ninjacart Operations Lead; scaled Rajasthan procurement to $12M GMV.",
            "Meera Kulkarni (CTO): IIT Roorkee CS; 7 yrs building computer vision & logistics engines at Delhivery.",
            "Vikram Mehta (Head of FPO Partnerships): 11 yrs rural banking & agri-credit at NABARD partner NBFC.",
            "Advisors: Former VP Supply Chain at ITC Agri & Seed Partner at Bharat Innovation Fund.",
        ],
    ),
    (
        "Competitive Moat & $750K Seed Ask",
        [
            "Defensibility: Proprietary farm-gate grading dataset (180K+ labeled images) + dual-sided liquidity moat.",
            "Competitors lack integrated cold-chain slot routing and T+1 NBFC-backed settlement.",
            "Funding Ask: Raising $750K Seed Round for 18 months runway.",
            "Use of Funds: 45% Engineering & AI Grading, 35% FPO/Buyer Expansion, 20% Working-Capital Ops.",
        ],
    ),
]


def generate_pdf(output_path: Path) -> None:
    """Render the 10-slide sample pitch deck PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_w, page_h = landscape(letter)
    c = canvas.Canvas(str(output_path), pagesize=(page_w, page_h))

    for idx, (title, bullets) in enumerate(SLIDES, start=1):
        # Header band
        c.setFillColor(colors.HexColor("#0F172A"))
        c.rect(0, page_h - 95, page_w, 95, stroke=0, fill=1)

        # Slide title (largest font on page for title inference)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(48, page_h - 58, title)

        # Slide number badge
        c.setFillColor(colors.HexColor("#38BDF8"))
        c.setFont("Helvetica-Bold", 11)
        c.drawRightString(page_w - 48, page_h - 56, f"SLIDE {idx} / {len(SLIDES)}")

        # Body bullets
        c.setFillColor(colors.HexColor("#1E293B"))
        c.setFont("Helvetica", 14)
        y = page_h - 150
        for bullet in bullets:
            c.setFillColor(colors.HexColor("#0284C7"))
            c.drawString(52, y, "•")
            c.setFillColor(colors.HexColor("#1E293B"))
            c.drawString(72, y, bullet)
            y -= 48

        # Footer
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica", 9)
        c.drawString(48, 28, "AgroGrid Technologies Pvt. Ltd. — Confidential Seed Pitch Deck (Sample Data for PitchLenz)")
        c.showPage()

    c.save()


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "sample_data" / "sample_pitch_deck.pdf"
    generate_pdf(target)
    print(f"Generated {target}")
