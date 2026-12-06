"""
File: 1_build_index.py
Role: Knowledge Base Construction
Description:
    Loads EU funding programme descriptions (real text from official sources),
    generates sentence embeddings using sentence-transformers, and builds a
    FAISS vector index for fast semantic search.

    Each EU fund is represented as a text document describing its objectives,
    eligible activities, and target beneficiaries — exactly as a municipal
    officer would read them.

    Outputs:
        data/faiss_index/index.faiss   – FAISS vector index
        data/faiss_index/metadata.json – fund names and texts
"""

import os
import json
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.text_utils import normalize_whitespace  # noqa: E402

os.makedirs("data/faiss_index", exist_ok=True)

# ── Real EU fund descriptions (sourced from official EU programme summaries) ──
EU_FUNDS = [
    {
        "name": "Horizon Europe – Digital, Industry and Space Cluster",
        "text": """Horizon Europe is the EU's key funding programme for research and innovation.
        The Digital, Industry and Space cluster supports research in artificial intelligence,
        cybersecurity, advanced manufacturing, robotics, and space technologies. It funds
        collaborative projects between universities, research institutions, and companies.
        Eligible activities include R&D projects, innovation actions, and coordination support.
        Target beneficiaries: research organisations, universities, SMEs, large companies,
        public bodies. Budget: €13.6 billion for 2021-2027. Focus areas: AI and data,
        photonics, robotics, next generation internet, advanced computing."""
    },
    {
        "name": "ERDF – European Regional Development Fund",
        "text": """The European Regional Development Fund aims to strengthen economic and social
        cohesion in the EU by correcting imbalances between regions. It supports investment
        in innovation, digitalisation, competitiveness of SMEs, climate change adaptation,
        sustainable urban development, and infrastructure. Eligible activities include
        productive investment in enterprises, investment in infrastructure, regional
        development initiatives, and technical assistance. Target beneficiaries: regional
        and local authorities, SMEs, research institutions, NGOs. Focus: smart growth,
        sustainable growth, inclusive growth. Priority areas include energy efficiency,
        renewable energy, digital infrastructure, sustainable transport."""
    },
    {
        "name": "ESF+ – European Social Fund Plus",
        "text": """The European Social Fund Plus is the EU's main instrument for investing in
        people and supporting employment, education, and social inclusion. It funds
        training programmes, employment services, social integration measures, healthcare
        access, and anti-poverty initiatives. Eligible activities: vocational training,
        job placement services, social enterprise support, childcare, healthcare reforms.
        Target beneficiaries: unemployed persons, young people, migrants, people with
        disabilities, low-income households, public employment services, NGOs, municipalities.
        Focus areas: access to employment, social inclusion, education and training,
        active and healthy ageing."""
    },
    {
        "name": "Cohesion Fund",
        "text": """The Cohesion Fund supports environment and transport infrastructure in
        EU member states whose Gross National Income per inhabitant is below 90% of the
        EU average. It finances major infrastructure projects in transport, environment,
        and energy. Eligible activities: Trans-European Transport Networks (TEN-T),
        environment infrastructure, energy efficiency, renewable energy, urban transport,
        waste management, water supply and sanitation. Target beneficiaries: national
        and regional governments, public utilities, infrastructure operators."""
    },
    {
        "name": "LIFE Programme – Environment and Climate Action",
        "text": """The LIFE Programme is the EU's funding instrument for environment, nature,
        and climate action. It co-finances projects that contribute to the European Green Deal,
        biodiversity strategy, and climate neutrality goals. Eligible activities: nature
        conservation, biodiversity protection, circular economy, waste reduction, clean
        energy transition, climate change mitigation and adaptation, environmental governance.
        Target beneficiaries: public authorities, NGOs, private companies, research
        organisations. Sub-programmes: Nature and Biodiversity, Circular Economy and
        Quality of Life, Clean Energy Transition, Climate Change Mitigation and Adaptation."""
    },
    {
        "name": "Erasmus+ – Education, Training, Youth and Sport",
        "text": """Erasmus+ is the EU programme for education, training, youth and sport.
        It supports learning mobility for students, teachers, and staff, as well as
        institutional cooperation between universities, schools, vocational training
        centres, and youth organisations. Eligible activities: student exchanges,
        staff mobility, joint degree programmes, capacity building, youth exchanges,
        volunteering, sport events. Target beneficiaries: universities, schools,
        vocational training institutions, youth organisations, municipalities,
        NGOs, sport organisations. Focus: inclusive education, digital skills,
        green transition, democratic participation."""
    },
    {
        "name": "Just Transition Fund (JTF)",
        "text": """The Just Transition Fund supports territories most affected by the transition
        towards a climate-neutral economy, particularly regions dependent on fossil fuels
        and carbon-intensive industries. It provides support for economic diversification,
        worker retraining, clean energy development, and social support measures.
        Eligible activities: investment in SMEs, creation of new firms, research and
        innovation, clean energy, environmental rehabilitation of industrial sites,
        upskilling and reskilling of workers. Target beneficiaries: local and regional
        authorities, enterprises, workers in transition regions, research organisations."""
    },
    {
        "name": "Connecting Europe Facility (CEF)",
        "text": """The Connecting Europe Facility supports the development of high-performing,
        sustainable, and interconnected trans-European networks in transport, energy and
        digital sectors. It finances infrastructure projects that remove bottlenecks,
        enhance cross-border connections, and improve interoperability. Eligible activities:
        railway infrastructure, road safety, inland waterways, smart energy grids,
        broadband networks, 5G corridors. Target beneficiaries: national governments,
        infrastructure managers, transport operators, energy system operators,
        telecommunications providers."""
    },
    {
        "name": "European Agricultural Fund for Rural Development (EAFRD)",
        "text": """The EAFRD supports rural development across the EU through the Common
        Agricultural Policy. It funds agricultural competitiveness, sustainable land
        management, rural economy diversification, and quality of life in rural areas.
        Eligible activities: farm modernisation, agri-environment schemes, organic farming,
        rural infrastructure, broadband in rural areas, support for young farmers,
        LEADER community-led local development. Target beneficiaries: farmers, rural
        enterprises, municipalities, local action groups, agricultural cooperatives."""
    },
    {
        "name": "Asylum, Migration and Integration Fund (AMIF)",
        "text": """AMIF promotes the efficient management of migration flows and supports
        a common approach to asylum and immigration in the EU. It funds integration
        measures for third-country nationals, return assistance, and asylum procedures.
        Eligible activities: language training and civic integration courses, access to
        education and healthcare for migrants, vocational guidance, social assistance,
        voluntary return programmes, asylum reception conditions. Target beneficiaries:
        migrants, refugees, asylum seekers, municipalities, NGOs, national authorities,
        integration service providers."""
    },
    {
        "name": "InvestEU Programme",
        "text": """InvestEU brings together under one roof the financial instruments previously
        supported by the EU. It mobilises public and private investment for sustainable
        infrastructure, research and innovation, SMEs, and social investment. Eligible
        activities: infrastructure investment, digital transformation, green economy,
        healthcare, education, microfinance, social enterprise financing. Target
        beneficiaries: financial intermediaries, municipalities, regional authorities,
        companies of all sizes, social enterprises, research institutions. Focus:
        sustainable infrastructure, research and innovation, SMEs and small midcaps,
        social investment and skills."""
    },
    {
        "name": "EU4Health Programme",
        "text": """EU4Health is the EU's ambitious standalone health programme responding
        to the lessons learned from the COVID-19 pandemic. It strengthens health systems,
        promotes health across all policies, and implements EU health legislation.
        Eligible activities: crisis preparedness, pharmaceutical stockpiling, cancer
        prevention, rare diseases, cross-border healthcare, health data infrastructure,
        antimicrobial resistance. Target beneficiaries: health authorities, hospitals,
        research institutions, NGOs, municipalities with health responsibilities."""
    },
]


def build_index(model_name: str = "all-MiniLM-L6-v2"):
    """
    Build FAISS vector index from EU fund descriptions.

    Steps:
    1. Load sentence transformer model
    2. Encode all fund texts into dense vectors
    3. Build FAISS flat L2 index
    4. Save index and metadata to disk
    """
    print("Loading sentence transformer model...")
    model = SentenceTransformer(model_name)

    texts = [normalize_whitespace(f["text"]) for f in EU_FUNDS]
    names = [f["name"] for f in EU_FUNDS]

    print(f"Encoding {len(texts)} EU fund descriptions...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Build FAISS index (Inner Product = cosine similarity for normalized vectors)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, "data/faiss_index/index.faiss")

    # Save metadata (reuse the already-normalized texts so the embeddings
    # and the served fund descriptions never drift apart)
    metadata = [{"name": name, "text": text} for name, text in zip(names, texts)]
    with open("data/faiss_index/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Index built: {index.ntotal} vectors, dim={dim}")
    print("✓ Saved → data/faiss_index/index.faiss")
    print("✓ Saved → data/faiss_index/metadata.json")
    return index, metadata


if __name__ == "__main__":
    build_index()
