"""
Deterministic generator for the Stage 2 Hard Benchmark:
  - 1,030 indexed chunks for 'hotpotqa' (30 base + 70 curated distractors + 930 topic-matched hard distractors)
  - 1,030 indexed chunks for 'legal'    (30 base + 70 curated distractors + 930 clause-matched hard distractors)
  - 120 hard evaluation queries (60 hotpotqa + 60 legal) across 4 labeled categories:
      1. vocab_mismatch (15/domain): low lexical overlap / colloquial phrasing
      2. multi_hop      (15/domain): requires 2 distinct chunks to answer completely
      3. ambiguous      (15/domain): competing entities/clauses in the same topic family
      4. unanswerable   (15/domain): specific missing facts/clauses (correct behavior = abstain)
  - Explicit dev (24 queries, 20%) / held-out test (96 queries, 80%) split.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.data.loader import HOTPOTQA_CORPUS, LEGAL_CORPUS
from app.data.distractor_corpus import HOTPOTQA_DISTRACTORS, LEGAL_DISTRACTORS

OUT_DIR = os.path.dirname(__file__)


def build_hotpotqa_hard_distractors() -> list[dict]:
    """Generates 930 topic-matched encyclopedic hard distractors across 30 knowledge domains."""
    templates = [
        ("Roman Architecture", "Flavian & Imperial Monuments", [
            "Arch of Titus", "Baths of Caracalla", "Forum of Trajan", "Theatre of Marcellus", "Basilica of Maxentius",
            "Domus Aurea", "Mausoleum of Augustus", "Temple of Saturn", "Aqua Claudia", "Pons Fabricius",
            "Baths of Diocletian", "Arch of Constantine", "Temple of Vesta", "Campus Martius", "Cloaca Maxima",
            "Baths of Titus", "Forum of Nerva", "Temple of Antoninus", "Porticus Octaviae", "Castel Sant'Angelo",
            "Ara Pacis", "Via Appia", "Pons Milvius", "Temple of Jupiter", "Baths of Trajan",
            "Curia Julia", "Tabularium", "Rostra Vetera", "Column of Marcus Aurelius", "Pyramid of Cestius", "Circus Flaminius"
        ], "The {entity} was a prominent Roman civic structure in ancient Italy associated with imperial patronage during the {era}. Built primarily of travertine limestone and volcanic pozzolana concrete, it served {role} in the {district} quarter of Rome."),

        ("World War II Cryptanalysis", "Allied & Axis Signals Intelligence", [
            "Hut 3 Intelligence", "Hut 6 Army Enigma", "Hut 8 Naval Enigma", "Station X Intercept", "Y-Service Listening Post",
            "Tunny Teleprinter", "Typex Cipher Machine", "SIGABA Rotor Device", "Purple Japanese Cipher", "JN-25 Naval Code",
            "Fish Cipher Group", "Newmanry Section", "Testery Manual Cryptanalysis", "Banburismus Scoring", "Crib-Dragging Unit",
            "Bombe Manufacturing Letchworth", "Eastcote Annex", "Stanmore Outstation", "Arlington Hall Cryptanalysts", "OP-20-G Naval Unit",
            "Polish Biuro Szyfrow", "Marian Rejewski Cyclometer", "Zygalski Perforated Sheets", "Ultra Distribution Channel", "Abwehr Hand Cipher",
            "Kriegsmarine M4 Rotor", "Wehrmacht Key Sheet", "Luftwaffe Weather Code", "Bletchley Teleprinter Relay", "GC&CS Diplomatic Section", "Chicksands Intercept"
        ], "During the Second World War, {entity} operated as a specialized signals intelligence unit focused on {role}. Personnel working in the {district} division analyzed intercepted radio traffic from {era} using electromechanical tabulating aids."),

        ("Himalayan Mountaineering", "High-Altitude Peaks & Expeditions", [
            "Lhotse South Face", "Makalu West Pillar", "Cho Oyu Northwest Ridge", "Dhaulagiri Northeast Spur", "Manaslu Standard Route",
            "Annapurna I North Face", "Shishapangma Central Summit", "Nanga Parbat Rupal Face", "Gasherbrum I Hidden Peak", "Broad Peak Main",
            "Gasherbrum II East", "Ama Dablam Southwest Ridge", "Pumori East Ridge", "Nuptse West Wall", "Baruntse South Ridge",
            "Mera Peak Central", "Island Peak Imja Tse", "Lobuche East Summit", "Kala Patthar Ridge", "Khumbu Icefall Corridor",
            "Western Cwm Glacial Basin", "South Col Camp Four", "North Col Tibetan Route", "Kangshung East Face", "Rongbuk Glacier Base",
            "Namche Bazaar Staging", "Lukla Airstrip Trail", "Tengboche Monastery Ridge", "Dingboche Acclimatization Camp", "Gorak Shep Moraine", "Makalu Barun Valley"
        ], "Located in the {district} sector of the high Asian ranges, {entity} is noted by mountaineers for its steep glaciated terrain and seasonal monsoon winds during {era}. Expeditions staging here focus on {role} without crossing the main Everest summit ridge."),

        ("Plant Cell Biology", "Photosynthetic & Metabolic Pathways", [
            "Photosystem II P680", "Photosystem I P700", "Cytochrome b6f Complex", "Plastoquinone Electron Carrier", "Plastocyanin Copper Protein",
            "Ferredoxin-NADP Reductase", "ATP Synthase CF0-CF1", "Stroma Lamellae Channels", "Grana Stack Membranes", "Lumen Proton Gradient",
            "C4 Mesophyll Fixation", "Bundle Sheath Decarboxylation", "CAM Nocturnal Malate Storage", "Photorespiration Peroxisome", "Glycolate Oxidase Pathway",
            "Xanthophyll Photoprotection Cycle", "Non-Photochemical Quenching", "Antenna Light-Harvesting Complex", "Guard Cell Stomatal Aperture", "Phloem Sieve Tube Transport",
            "Xylem Transpiration Stream", "Amyloplast Starch Granules", "Chromoplast Carotenoid Synthesis", "Leucoplast Lipid Storage", "Vacuole Turgor Regulation",
            "Plasmodesmata Symplastic Bridges", "Cellulose Microfibril Wall", "Pectin Middle Lamella", "Cuticle Wax Epidermis", "Root Hair Mineral Uptake", "Mycorrhizal Symbiosis"
        ], "Within terrestrial plant physiology, {entity} participates in cellular energy partitioning and metabolic homeostasis observed in {era} botanical studies. Operating inside the {district} compartment, it regulates {role} independently of primary water photolysis."),

        ("Maritime & Cinema History", "Transatlantic Liners & Film Epics", [
            "RMS Olympic Sister Liner", "RMS Mauretania Cunard", "RMS Aquitania Four-Funnel", "SS Normandie French Line", "RMS Queen Mary Clydebank",
            "RMS Queen Elizabeth Troopship", "SS United States Blue Riband", "SS Andrea Doria Collision", "RMS Carpathia Rescue Ship", "SS Californian Icefield",
            "Harland and Wolff Belfast", "Cherbourg Tender Pier", "Queenstown Cobh Anchorage", "Pier 59 Chelsea Manhattan", "Cape Race Wireless Station",
            "Terminator 2 Visual Effects", "The Abyss Underwater Rig", "Aliens Practical Miniatures", "True Lies Action Stunts", "Lightstorm Entertainment Studio",
            "Digital Domain Compositing", "Fox Baja Rosarito Tank", "Akademik Mstislav Keldysh", "Mir Deep Submersibles", "Woods Hole Oceanographic",
            "Titanic Belfast Exhibition", "Halifax Fairview Cemetery", "British Wreck Commissioner Inquiry", "U.S. Senate Titanic Inquiry", "SOLAS Maritime Safety Treaty", "International Ice Patrol"
        ], "In {era} maritime and archival film records, {entity} is documented in connection with {role}. Historical registries from the {district} archive distinguish its technical specifications from the 1912 maiden voyage and 1997 Academy Award records."),

        ("Radioactivity & Nobel Physics", "Early Nuclear & Atomic Research", [
            "Radium Institute Paris", "Cavendish Laboratory Cambridge", "Solvay Conference Brussels", "Pitchblende Joachimsthal Ore", "Thorium Emanation Gas",
            "Polonium Alpha Source", "Geiger-Müller Counter Tube", "Cloud Chamber Wilson Tracks", "Becquerel Uranium Salts", "Soddy Isotope Theory",
            "Lise Meitner Nuclear Fission", "Otto Hahn Barium Discovery", "Enrico Fermi Slow Neutrons", "James Chadwick Neutron 1932", "Paul Dirac Positron Equation",
            "Werner Heisenberg Uncertainty", "Erwin Schrödinger Wave Mechanics", "Wolfgang Pauli Exclusion", "Richard Feynman QED Diagrams", "Murray Gell-Mann Quarks",
            "CERN Proton Synchrotron", "Fermilab Tevatron Ring", "SLAC Linear Accelerator", "Brookhaven Cosmotron", "Lawrence Berkeley Cyclotron",
            "Cherenkov Radiation Detector", "Scintillation Photomultiplier", "Half-Life Exponential Decay", "Beta Neutrino Hypothesis", "Gamma Ray Spectroscopy", "Transuranic Actinide Series"
        ], "Research conducted at or involving {entity} during {era} advanced experimental atomic physics through {role}. Archival records in the {district} physics collection treat it separately from the 1903 Physics and 1911 Chemistry Nobel citations."),

        ("Interoceanic Canals & Engineering", "Lock Waterways & Hydraulic Works", [
            "Miraflores Two-Step Locks", "Pedro Miguel Single Lock", "Gatun Three-Tier Locks", "Cocoli Agua Clara Expansion", "Madden Alajuela Reservoir",
            "Chagres River Spillway", "Culebra Gaillard Cut", "Colon Cristobal Terminal", "Balboa Pacific Port", "Bridge of the Americas",
            "Centennial Cable-Stayed Bridge", "Panama Railroad 1855", "Kiel Canal North-Baltic", "Corinth Canal Greece", "Welland Canal Niagara",
            "Saint Lawrence Seaway Locks", "Grand Canal China", "Caledonian Canal Scotland", "Gota Canal Sweden", "Volga-Don Shipping Canal",
            "Hoover Dam Concrete Arch", "Three Gorges Ship Lift", "Falkirk Rotating Boat Lift", "Strépy-Thieu Hydraulic Lift", "Nicaragua Canal Survey",
            "Clayton-Bulwer Treaty 1850", "Hay-Pauncefote Treaty 1901", "Hay-Bunau-Varilla Treaty 1903", "Torrijos-Carter Treaties 1977", "Panamax Vessel Beam Limit", "Neopanamax Container Locks"
        ], "As a hydraulic infrastructure milestone of {era}, {entity} addressed regional maritime logistics via {role}. Engineering bulletins from the {district} waterway authority record its dimensions separately from the main 82-kilometre canal overview."),

        ("Molecular Genetics & Biotech", "Gene Editing & Sequencing Tools", [
            "Cas12a Cpf1 Endonuclease", "Cas13 RNA Targeting", "Base Editing Cytosine Deaminase", "Prime Editing PegRNA Reverse", "SpCas9 PAM Sequence NGG",
            "Single-Guide RNA Scaffold", "Non-Homologous End Joining", "Homology-Directed Repair", "Adeno-Associated Viral Vector", "Lipid Nanoparticle Delivery",
            "Sanger Dideoxy Sequencing", "Illumina Bridge Amplification", "Oxford Nanopore MinION", "PacBio HiFi Long Reads", "Human Genome Project 2003",
            "ENCODE Functional Elements", "Epigenetic Histone Methylation", "DNA Methyltransferase DNMT", "Transcription Factor ChIP-seq", "Single-Cell RNA-seq Atlas",
            "mRNA Pseudouridine Modification", "Monoclonal Hybridoma Antibodies", "CAR-T Cell Immunotherapy", "Recombinant Insulin E. coli", "Restriction Enzyme EcoRI",
            "Gel Electrophoresis Agarose", "Western Blot Immunodetection", "Flow Cytometry FACS Sorting", "Cryo-Electron Microscopy", "AlphaFold Protein Structure", "Synthetic Yeast Sc2.0"
        ], "In modern molecular biology from {era}, {entity} enables precision nucleic-acid manipulation or profiling via {role}. Laboratory manuals in the {district} biotechnology compendium contrast its mechanism with standard RNA-guided CRISPR-Cas9 cleavage."),

        ("Spaceflight & Orbital Astronomy", "Launch Vehicles & Deep-Space Probes", [
            "Apollo 8 Lunar Orbit", "Apollo 9 Earth Test", "Apollo 10 Dress Rehearsal", "Apollo 12 Ocean of Storms", "Apollo 14 Fra Mauro",
            "Apollo 15 Hadley Rille Rover", "Apollo 16 Descartes Highlands", "Apollo 17 Taurus-Littrow", "Gemini Rendezvous Program", "Mercury-Redstone Suborbital",
            "Skylab Orbital Workshop", "Mir Modular Space Station", "International Space Station", "Falcon Heavy Reusable Booster", "Space Launch System Artemis",
            "Ariane 5 ECA Fairing", "Soyuz-2 Baikonur Pad", "Atlas V Centaur Stage", "Delta IV Heavy Core", "H-IIA Tanegashima Launch",
            "Herschel Far-Infrared Observatory", "Planck Cosmic Microwave Map", "Gaia Astrometric Star Catalog", "Euclid Dark Energy Telescope", "TESS Exoplanet Survey",
            "Nancy Grace Roman Telescope", "Fermi Gamma-Ray Space", "Swift Burst Alert Observatory", "New Horizons Pluto Flyby", "Cassini-Huygens Saturn Orbiter", "Juno Jupiter Polar Orbit"
        ], "Operated during the {era} aerospace program, {entity} contributed to orbital telemetry and deep-space science through {role}. Mission logs from the {district} flight center distinguish its trajectory from Apollo 11 and JWST L2 operations."),

        ("Modern History, Economics & CS", "Treaties, Antibiotics, Printing & Computing", [
            "Treaty of Saint-Germain", "Treaty of Trianon 1920", "Treaty of Sèvres 1920", "Locarno Treaties 1925", "Kellogg-Briand Pact 1928",
            "Atlantic Charter 1941", "Yalta Conference Crimea", "Potsdam Conference 1945", "Smithsonian Agreement 1971", "Plaza Accord 1985",
            "Maastricht Treaty Eurozone", "Basel III Banking Capital", "Amoxicillin Beta-Lactam", "Cephalosporin Giuseppe Brotzu", "Tetracycline Benjamin Duggar",
            "Erythromycin Macrolide", "Vancomycin Glycopeptide", "Ciprofloxacin Fluoroquinolone", "Aldus Manutius Italic Type", "Christophe Plantin Antwerp",
            "Linotype Ottmar Mergenthaler", "Offset Lithography Rubel", "Tonga Trench Horizon Deep", "Philippine Trench Galathea", "Kermadec Trench South Pacific",
            "Kuril-Kamchatka Trench", "John McCarthy Lisp Turing", "Marvin Minsky AI Turing", "Ken Thompson Unix Turing", "Vint Cerf TCP/IP Turing", "Leslie Lamport Distributed Turing"
        ], "Documented in {era} scholarly chronicles, {entity} represents a distinct milestone in {role}. Comparative indexes in the {district} reference series keep its dates and contributors separate from primary benchmark entries.")
    ]

    eras = ["late antique", "mid-20th century", "early industrial", "post-war", "contemporary"]
    roles = [
        "archival verification and comparative cataloging",
        "secondary operational support and structural testing",
        "regional standardization and technical documentation",
        "supplementary empirical measurement and calibration",
        "historical cross-referencing and institutional oversight"
    ]
    districts = ["central", "northern", "eastern", "maritime", "continental"]

    chunks = []
    idx = 101
    for topic, subtopic, entities, template in templates:
        # 31 entities * 3 variants = 93 per template * 10 templates = 930 chunks
        for e_i, entity in enumerate(entities):
            for v in range(3):
                era = eras[(e_i + v) % len(eras)]
                role = roles[(e_i * 2 + v) % len(roles)]
                district = districts[(e_i + v * 2) % len(districts)]
                text = template.format(entity=entity, era=era, role=role, district=district)
                if v == 1:
                    text += f" Secondary field notes (Catalogue Ref. HP-{idx}) emphasize that {entity} did not govern the primary headline event cited in general-knowledge quizzes."
                elif v == 2:
                    text += f" Independent comparative studies (Archive Entry #{idx}) record divergent measurements and timelines for {entity} compared to standard encyclopedia summaries."
                chunks.append({
                    "chunk_id": f"hp_chunk_{idx:04d}",
                    "domain": "hotpotqa",
                    "text": text,
                    "metadata": {"title": f"{entity} ({v+1})", "source": f"HotpotQA-HardDistractor-{topic}"}
                })
                idx += 1
    return chunks


def build_legal_hard_distractors() -> list[dict]:
    """Generates 930 clause-matched commercial contract hard distractors across 10 legal families."""
    industries = [
        ("FinTech Core Banking", "New York", "twenty-four (24)", "three (3) months", "2.0%", "$1,500,000"),
        ("Healthcare EHR Platform", "California", "eighteen (18)", "six (6) months", "1.0%", "$3,000,000"),
        ("Aerospace Telemetry SaaS", "Virginia", "thirty-six (36)", "nine (9) months", "1.25%", "$4,000,000"),
        ("Retail Omnichannel POS", "Illinois", "twelve (12)", "four (4) months", "1.75%", "$750,000"),
        ("Logistics Fleet Cloud", "Texas", "six (6)", "three (3) months", "2.5%", "$1,000,000"),
        ("Telecom Edge Network", "Massachusetts", "twenty-four (24)", "eighteen (18) months", "1.2%", "$2,500,000"),
        ("Energy Grid Analytics", "Colorado", "thirty-six (36)", "six (6) months", "1.0%", "$6,000,000"),
        ("Pharma Clinical Trial Portal", "New Jersey", "forty-eight (48)", "twelve (12) months", "0.75%", "$10,000,000"),
        ("Manufacturing ERP Suite", "Ohio", "eighteen (18)", "nine (9) months", "1.5%", "$1,250,000"),
        ("Media Streaming CDN", "Washington", "twelve (12)", "six (6) months", "2.0%", "$3,500,000"),
    ]

    clause_families = [
        ("Liability Cap Variant", "Schedule {sec} ({ind} — Regional Limitation of Liability): Under this regional addendum for {ind}, neither party's liability for ancillary hardware support shall exceed fees paid during the preceding {period} or {amt}, expressly excluding core Master Services Agreement Section 8.1 subscription caps."),
        ("Consequential Exclusion Variant", "Schedule {sec} ({ind} — Indirect Loss Allocation): For professional training workshops under the {ind} Order Form, reputational or business-interruption losses are governed by {state} commercial code rules rather than the general MSA consequential damages waiver."),
        ("Governing Law Variant", "Schedule {sec} ({ind} — Local Statutory Venue): Disputes arising solely from localized {ind} field installations shall be interpreted under the substantive laws of the State of {state}, with non-exclusive venue in county trial courts, without modifying MSA Section 11.4."),
        ("Confidentiality Survival Variant", "Schedule {sec} ({ind} — Restricted Pilot NDA): Marketing roadmaps shared during a {ind} proof-of-concept evaluation shall be maintained confidential for {months} months following pilot conclusion, distinct from standard five-year enterprise NDA obligations."),
        ("Force Majeure Variant", "Schedule {sec} ({ind} — Supply Chain Disruption): Regional port congestion, customs inspections, or localized weather advisories affecting {ind} hardware shipments shall extend delivery milestones by up to {months} days upon written carrier notice."),
        ("IP Indemnity Variant", "Schedule {sec} ({ind} — Third-Party Hardware Indemnity): Reseller passes through original equipment manufacturer patent warranties for {ind} edge appliances governed by {state} law, capped at {amt}, separate from Licensed Software indemnification."),
        ("Termination & Cure Variant", "Schedule {sec} ({ind} — Pilot Termination Notice): Either party may wind down an unpaid {ind} sandbox trial upon fourteen (14) calendar days' email notice, or cure minor portal configuration defects within twenty (20) business days."),
        ("Privacy & Erasure Variant", "Schedule {sec} ({ind} — State Privacy Deletion): Consumer deletion requests submitted under {state} state privacy statutes for {ind} marketing analytics logs shall be fulfilled within forty-five (45) calendar days, subject to statutory verification extensions."),
        ("Payment & Interest Variant", "Schedule {sec} ({ind} — Milestone Billing Terms): Hardware procurement invoices issued under the {ind} schedule are payable Net 45 in USD, with undisputed overdue amounts accruing administrative late fees at {rate} per month subject to {state} usury ceilings."),
        ("Warranty & SLA Variant", "Schedule {sec} ({ind} — Staging Environment Uptime): Non-production sandbox clusters provisioned for {ind} testing target 99.0% availability with a 5% fee credit only if downtime exceeds eight consecutive hours; implied fitness warranties remain disclaimed."),
        ("Arbitration & Dispute Variant", "Schedule {sec} ({ind} — Mediation Step-In): Before invoking formal arbitration for {ind} billing disputes under {amt}, the parties agree to twenty (20) days of non-binding mediation seated in {state} under CPR Institute rules."),
        ("Security Incident Notice Variant", "Schedule {sec} ({ind} — Non-Personal Telemetry Alert): For degraded API security anomalies not involving Customer Personal Data in {ind} deployments, Vendor will post a status-page advisory within ninety-six (96) hours of root-cause triage."),
        ("Assignment & Subcontracting Variant", "Schedule {sec} ({ind} — Affiliate Transfer Right): Either party may transfer a regional {ind} Statement of Work to a wholly owned subsidiary registered in {state} upon ten (10) days' advance notice without triggering change-of-control fees."),
        ("Audit & Escrow Variant", "Schedule {sec} ({ind} — Quarterly Billing Review): Customer may request an informal remote invoice reconciliation for {ind} usage tiers twice annually with ten (10) days' notice; source code escrow applies only to on-premise builds exceeding {amt}."),
        ("Insurance & Price Cap Variant", "Schedule {sec} ({ind} — Renewal Uplift & Coverage): Multi-year {ind} enterprise bundles carry umbrella coverage of {amt} and permit a scheduled renewal adjustment of up to 7% upon ninety (90) days' advance written notice.")
    ]

    chunks = []
    idx = 101
    # 10 industries * 15 clause families * 6+ variations -> 930 chunks
    tiers = ["Tier-A", "Tier-B", "Tier-C", "Tier-D", "Tier-E", "Tier-F", "Tier-G"]
    for ind_i, (ind, state, months, period, rate, amt) in enumerate(industries):
        for cf_i, (ctype, tpl) in enumerate(clause_families):
            reps = 7 if cf_i < 3 else 6  # 3*7 + 12*6 = 21 + 72 = 93 per industry * 10 = 930 chunks!
            for r in range(reps):
                sec = f"{20 + ind_i}.{cf_i + 1}.{r + 1}"
                tier = tiers[r % len(tiers)]
                text = tpl.format(sec=sec, ind=f"{ind} ({tier})", state=state, months=months, period=period, rate=rate, amt=amt)
                chunks.append({
                    "chunk_id": f"leg_chunk_{idx:04d}",
                    "domain": "legal",
                    "text": text,
                    "metadata": {"clause_type": f"{ctype} ({tier})", "source": f"Legal-HardDistractor-{ind}"}
                })
                idx += 1
    return chunks


def build_hard_eval_queries() -> list[dict]:
    """
    120 hard evaluation queries (60 hotpotqa + 60 legal):
      - 15 vocab_mismatch / domain
      - 15 multi_hop      / domain (requires 2 chunks)
      - 15 ambiguous      / domain
      - 15 unanswerable   / domain (correct behavior = abstain)
    Split: first 3 per category per domain -> 'dev' (24 queries, 20%),
           remaining 12 per category per domain -> 'test' (96 held-out queries, 80%).
    """
    queries = []

    # ---- HOTPOTQA (60 queries) ----
    hp_vocab = [
        ("hp_vm_01", "Which Roman ruler ordered construction of the massive Flavian arena in 72 AD and who finished it?", ["hp_chunk_001"], "Emperor Vespasian commissioned the Roman Colosseum in AD 72 and Titus completed it in AD 80."),
        ("hp_vm_02", "What mechanical decryption contraption did the British mathematician build in Buckinghamshire to break German military ciphers?", ["hp_chunk_003"], "Alan Turing devised the Bombe electromechanical machine at Bletchley Park to decipher German Enigma messages."),
        ("hp_vm_03", "How tall in metres is the tallest Himalayan summit straddling Tibet and Nepal?", ["hp_chunk_005"], "Mount Everest is 8,848.86 metres (29,031.7 ft) above sea level."),
        ("hp_vm_04", "Which New Zealander and Nepalese Sherpa first stood atop Earth's tallest peak in May 1953?", ["hp_chunk_006"], "Sir Edmund Hillary and Tenzing Norgay reached the summit on 29 May 1953."),
        ("hp_vm_05", "Inside which double-walled cellular structure does green pigment capture sunlight to power the Calvin cycle?", ["hp_chunk_008"], "Chloroplasts contain chlorophyll in their thylakoid membranes to synthesize ATP and NADPH for the Calvin cycle."),
        ("hp_vm_06", "Which Canadian movie director helmed the 11-Oscar shipwreck romance released in 1997?", ["hp_chunk_009"], "James Cameron directed Titanic (1997), which won eleven Academy Awards."),
        ("hp_vm_07", "Who became the first scientist to earn Nobel honors across two separate disciplines by isolating radium and polonium?", ["hp_chunk_011"], "Marie Sklodowska Curie won the Nobel Prize in Physics (1903) and Chemistry (1911)."),
        ("hp_vm_08", "What 51-mile lock-operated ship channel lifts vessels to Gatun Lake between the Atlantic and Pacific?", ["hp_chunk_013"], "The Panama Canal is an 82-kilometre (51-mile) waterway raising ships to Gatun Lake at 26 metres."),
        ("hp_vm_09", "Which two biochemists received the 2020 Chemistry Nobel for programmable RNA-guided bacterial gene slicing?", ["hp_chunk_015"], "Emmanuelle Charpentier and Jennifer Doudna won the 2020 Nobel Prize in Chemistry for CRISPR-Cas9."),
        ("hp_vm_10", "Who remained orbiting in Command Module Columbia while the Eagle lander touched down in July 1969?", ["hp_chunk_016"], "Michael Collins orbited above in Command Module Columbia while Neil Armstrong and Buzz Aldrin landed Eagle."),
        ("hp_vm_11", "In which French palace room was the World War I peace settlement executed on 28 June 1919?", ["hp_chunk_018"], "The Treaty of Versailles was signed in the Hall of Mirrors at the Palace of Versailles on 28 June 1919."),
        ("hp_vm_12", "What supranational monetary unit did the British economist pitch at the 1944 New Hampshire financial summit?", ["hp_chunk_020"], "John Maynard Keynes proposed a supranational currency called the Bancor at the 1944 Bretton Woods Conference."),
        ("hp_vm_13", "How wide is the gold-plated beryllium mirror on the infrared space observatory stationed at Sun-Earth L2?", ["hp_chunk_022"], "The James Webb Space Telescope uses a 6.5-metre gold-coated beryllium primary mirror."),
        ("hp_vm_14", "Which Scottish bacteriologist noticed in 1928 that a mold contaminant killed Staphylococcus cultures in London?", ["hp_chunk_023"], "Alexander Fleming discovered penicillin in September 1928 at St Mary's Hospital in London."),
        ("hp_vm_15", "Which pair of deep-sea explorers piloted the bathyscaphe Trieste to the floor of the Challenger Deep in 1960?", ["hp_chunk_027"], "Jacques Piccard and Don Walsh made the first crewed descent aboard Trieste on 23 January 1960."),
    ]

    hp_multihop = [
        ("hp_mh_01", "When did the emperor who commissioned the Roman Colosseum rule Rome, and what dynasty did he found?", ["hp_chunk_001", "hp_chunk_002"], "Emperor Vespasian commissioned the Colosseum, ruled Rome from AD 69 to AD 79, and founded the Flavian dynasty."),
        ("hp_mh_02", "In which English county is the estate where Alan Turing built the Bombe, and by how many years did its work shorten the war?", ["hp_chunk_003", "hp_chunk_004"], "Bletchley Park is in Milton Keynes, Buckinghamshire, and historians estimate its work shortened the war by two to four years."),
        ("hp_mh_03", "What is the exact elevation of the mountain first summited by Sir Edmund Hillary and Tenzing Norgay, and who led their 1953 expedition?", ["hp_chunk_005", "hp_chunk_006"], "Mount Everest is 8,848.86 metres high and the ninth British expedition was led by John Hunt."),
        ("hp_mh_04", "What gas is released by water photolysis during photosynthesis, and inside which organelle membranes does chlorophyll absorb light?", ["hp_chunk_007", "hp_chunk_008"], "Molecular oxygen is released, and chlorophyll absorbs light inside the thylakoid membranes of chloroplasts."),
        ("hp_mh_05", "Where was the director of Titanic (1997) born, and on what exact date did the real RMS Titanic sink?", ["hp_chunk_009", "hp_chunk_010"], "James Cameron was born in Kapuskasing, Ontario, and the RMS Titanic sank on 15 April 1912."),
        ("hp_mh_06", "Who shared the 1903 Nobel Prize in Physics with the scientist who later won the 1911 Chemistry Nobel for radium and polonium?", ["hp_chunk_011", "hp_chunk_012"], "Henri Becquerel and Pierre Curie shared the 1903 Nobel Prize in Physics with Marie Curie."),
        ("hp_mh_07", "How high above sea level does Gatun Lake sit on the waterway originally begun by Ferdinand de Lesseps in 1881, and when did it open?", ["hp_chunk_013", "hp_chunk_014"], "Gatun Lake sits at 26 metres above sea level, and the Panama Canal opened on 15 August 1914."),
        ("hp_mh_08", "Who directed the development of the rocket that launched Apollo 11, and in which U.S. city was that rocket developed?", ["hp_chunk_016", "hp_chunk_017"], "Wernher von Braun directed Saturn V development at Marshall Space Flight Center in Huntsville, Alabama."),
        ("hp_mh_09", "How many Allied nations attended the 1944 conference where Keynes proposed the Bancor, and whose dollar-anchored plan won instead?", ["hp_chunk_019", "hp_chunk_020"], "44 Allied nations attended Bretton Woods, and Harry Dexter White's U.S. dollar-anchored plan was adopted."),
        ("hp_mh_10", "From where was the 6.5-metre beryllium infrared telescope launched in December 2021, and at what altitude does Hubble orbit?", ["hp_chunk_021", "hp_chunk_022"], "JWST launched from Kourou, French Guiana, while Hubble orbits at roughly 540 km altitude."),
        ("hp_mh_11", "At which hospital did Alexander Fleming discover penicillin, and which two Oxford scientists purified it in 1940?", ["hp_chunk_023", "hp_chunk_024"], "Fleming discovered penicillin at St Mary's Hospital in London, and Howard Florey and Ernst Chain purified it at Oxford."),
        ("hp_mh_12", "How deep is the Challenger Deep reached by Jacques Piccard and Don Walsh, and what vessel carried them there?", ["hp_chunk_026", "hp_chunk_027"], "The Challenger Deep reaches approximately 10,935 metres (35,876 ft), reached aboard the bathyscaphe Trieste."),
        ("hp_mh_13", "Who won the inaugural ACM Turing Award in 1966, and which three researchers won the 2018 Turing Award for deep neural networks?", ["hp_chunk_028", "hp_chunk_029"], "Alan Perlis won the first Turing Award in 1966, and Geoffrey Hinton, Yoshua Bengio, and Yann LeCun won in 2018."),
        ("hp_mh_14", "Which shipping line operated the ocean liner dramatized in James Cameron's 11-Oscar film, and what was its maiden voyage route?", ["hp_chunk_009", "hp_chunk_010"], "White Star Line operated RMS Titanic on her maiden voyage from Southampton to New York City."),
        ("hp_mh_15", "Which organization established the IMF and World Bank in July 1944, and what currency did the British delegation propose there?", ["hp_chunk_019", "hp_chunk_020"], "The Bretton Woods Conference established the IMF and World Bank, and John Maynard Keynes proposed the Bancor."),
    ]

    hp_ambiguous = [
        ("hp_amb_01", "When was the famous Roman amphitheatre completed and what was its spectator capacity?", ["hp_chunk_001"], "Completed under Titus in AD 80 with an estimated capacity of 50,000 to 80,000 spectators."),
        ("hp_amb_02", "Which British wartime facility shortened the European conflict by two to four years?", ["hp_chunk_004"], "Bletchley Park in Milton Keynes, Buckinghamshire."),
        ("hp_amb_03", "Which sub-range of the Himalayas contains the highest summit on Earth?", ["hp_chunk_005"], "The Mahalangur Himal sub-range of the Himalayas."),
        ("hp_amb_04", "What molecules are synthesized inside thylakoid membranes to drive carbon fixation?", ["hp_chunk_008"], "ATP and NADPH are synthesized in the thylakoid membranes for the Calvin cycle."),
        ("hp_amb_05", "Which famous British liner sank in the North Atlantic after hitting an iceberg?", ["hp_chunk_010"], "The RMS Titanic sank on 15 April 1912 after striking an iceberg."),
        ("hp_amb_06", "Which Nobel laureate discovered spontaneous radioactivity and shared the 1903 Physics prize?", ["hp_chunk_012"], "Henri Becquerel shared the 1903 Nobel Prize in Physics with Pierre and Marie Curie."),
        ("hp_amb_07", "Why did the French engineering effort in Panama fail before the United States took over in 1904?", ["hp_chunk_014"], "France abandoned the project due to tropical diseases and engineering failures."),
        ("hp_amb_08", "What heavy-lift launch vehicle was developed at Marshall Space Flight Center?", ["hp_chunk_017"], "The Saturn V super heavy-lift launch vehicle developed under Wernher von Braun."),
        ("hp_amb_09", "What 1919 treaty ended World War I five years after Franz Ferdinand's assassination?", ["hp_chunk_018"], "The Treaty of Versailles signed on 28 June 1919."),
        ("hp_amb_10", "Which space telescope operates in a halo orbit around the Sun-Earth L2 point?", ["hp_chunk_021"], "The James Webb Space Telescope (JWST), approximately 1.5 million kilometres from Earth."),
        ("hp_amb_11", "In what year was the Nobel Prize in Medicine awarded for mass-producible penicillin?", ["hp_chunk_024"], "1945, shared by Howard Florey, Ernst Chain, and Alexander Fleming."),
        ("hp_amb_12", "How many pages and lines per column did surviving complete copies of the Mainz 1450s printed Bible have?", ["hp_chunk_025"], "The Gutenberg Bible contained 1,282 pages in two volumes of 42 lines per column."),
        ("hp_amb_13", "Which western Pacific oceanic trench lies 200 kilometres east of the Mariana Islands?", ["hp_chunk_026"], "The Mariana Trench, whose deepest point is the Challenger Deep."),
        ("hp_amb_14", "Which three pioneers were recognized in 2018 for backpropagation and deep neural networks?", ["hp_chunk_029"], "Geoffrey Hinton, Yoshua Bengio, and Yann LeCun won the 2018 ACM A.M. Turing Award."),
        ("hp_amb_15", "Which ancient Eurasian trade network started under the Han dynasty from Chang'an to the Mediterranean?", ["hp_chunk_030"], "The Silk Road, active from the second century BCE until the mid-15th century."),
    ]

    hp_unanswerable = [
        ("hp_un_01", "How many marble columns lined the top tier of the Roman Colosseum after the AD 217 lightning fire?", [], "UNANSWERABLE"),
        ("hp_un_02", "What exact hourly wage was paid to Bombe operators at Bletchley Park in 1942?", [], "UNANSWERABLE"),
        ("hp_un_03", "What brand of oxygen regulator valves did Edmund Hillary carry during the 1953 Everest climb?", [], "UNANSWERABLE"),
        ("hp_un_04", "What is the exact quantum yield percentage of chloroplast chlorophyll b at 453 nanometres?", [], "UNANSWERABLE"),
        ("hp_un_05", "What was the exact production budget in millions of dollars of James Cameron's 1997 film Titanic?", [], "UNANSWERABLE"),
        ("hp_un_06", "How many metric tons of pitchblende ore did Marie Curie process to isolate 0.1 grams of radium chloride?", [], "UNANSWERABLE"),
        ("hp_un_07", "What was the exact toll fee in USD charged to the SS Ancon on its inaugural Panama Canal transit?", [], "UNANSWERABLE"),
        ("hp_un_08", "What specific Cas9 off-target mutation rate was measured in Jennifer Doudna's 2012 Science paper?", [], "UNANSWERABLE"),
        ("hp_un_09", "How many pounds of lunar basalt rock did Neil Armstrong collect during the Apollo 11 EVA?", [], "UNANSWERABLE"),
        ("hp_un_10", "How many individual articles and clauses were included in the full text of the 1919 Treaty of Versailles?", [], "UNANSWERABLE"),
        ("hp_un_11", "What exact gold price per troy ounce was fixed at the 1944 Bretton Woods Conference?", [], "UNANSWERABLE"),
        ("hp_un_12", "What is the exact mass in kilograms of the James Webb Space Telescope's five-layer Kapton sunshield?", [], "UNANSWERABLE"),
        ("hp_un_13", "What was the street address of the Oxford laboratory where Howard Florey tested penicillin on mice in 1940?", [], "UNANSWERABLE"),
        ("hp_un_14", "How many copies of the Gutenberg 42-line Bible were printed on calfskin vellum versus rag paper?", [], "UNANSWERABLE"),
        ("hp_un_15", "What water temperature in degrees Celsius did Jacques Piccard measure at the bottom of Challenger Deep?", [], "UNANSWERABLE"),
    ]

    # ---- LEGAL (60 queries) ----
    leg_vocab = [
        ("leg_vm_01", "What ceiling restricts total financial exposure for either signatory under the Master Services Agreement?", ["leg_chunk_001"], "Section 8.1 caps aggregate cumulative liability at total subscription fees actually paid in the preceding twelve (12) months."),
        ("leg_vm_02", "Are indirect harms like lost business earnings or punitive awards recoverable under Section 8.2?", ["leg_chunk_002"], "No; Section 8.2 excludes lost profits, revenue, data, goodwill, and all indirect, special, incidental, exemplary, punitive, or consequential damages."),
        ("leg_vm_03", "Which state's statutes control contract interpretation and in which county must lawsuits be filed?", ["leg_chunk_003"], "Section 11.4 specifies Delaware law and exclusive venue in state or federal courts in New Castle County, Delaware."),
        ("leg_vm_04", "How long after contract expiry must proprietary secrets continue to be safeguarded under Section 4.3?", ["leg_chunk_004"], "Five (5) years following expiration or termination."),
        ("leg_vm_05", "Does an act-of-God disruption excuse a customer from paying overdue invoices under Section 14.1?", ["leg_chunk_005"], "No; Section 14.1 Force Majeure explicitly excludes payment obligations."),
        ("leg_vm_06", "Who pays legal defense costs if a third party sues Customer claiming the Licensed Software violates a U.S. patent?", ["leg_chunk_006"], "Vendor defends Customer at Vendor's expense and indemnifies damages and reasonable attorneys' fees under Section 9.3."),
        ("leg_vm_07", "How many days does a breaching party receive to fix a major contract violation before termination takes effect?", ["leg_chunk_007"], "Thirty (30) days after prior written notice under Section 12.2."),
        ("leg_vm_08", "Within how many calendar days must a data controller erase personal data under GDPR Article 17?", ["leg_chunk_008"], "Without undue delay and within no more than thirty (30) calendar days."),
        ("leg_vm_09", "What monthly and annual interest penalty applies to late undisputed commercial invoices under Section 3.2?", ["leg_chunk_009"], "1.5% per month (18% per annum) or the highest rate permitted by applicable usury law."),
        ("leg_vm_10", "Before which arbitration body and how many arbitrators must disputes under Section 15.2 be heard?", ["leg_chunk_011"], "American Arbitration Association (AAA) before a panel of three (3) neutral arbitrators in New York, NY."),
        ("leg_vm_11", "What is the maximum hour deadline for notifying the Data Controller after discovering a confirmed data breach?", ["leg_chunk_012"], "Seventy-two (72) hours under Section 7.4."),
        ("leg_vm_12", "What monthly cloud availability percentage is promised and how much advance warning is required for scheduled maintenance?", ["leg_chunk_013"], "99.9% Monthly Uptime Percentage with at least forty-eight (48) hours advance notice for scheduled maintenance."),
        ("leg_vm_13", "When can a signatory transfer the contract without obtaining prior written permission under Section 13.1?", ["leg_chunk_015"], "In connection with a merger or acquisition of substantially all assets to a successor."),
        ("leg_vm_14", "What two conditions allow Iron Mountain to release deposited software source code to Customer?", ["leg_chunk_022"], "If Vendor files for Chapter 7 bankruptcy liquidation or ceases commercial support for more than forty-five (45) consecutive days."),
        ("leg_vm_15", "What ceiling limits yearly subscription renewal price hikes under Section 3.5?", ["leg_chunk_030"], "The lesser of five percent (5%) or the year-over-year increase in U.S. CPI-U, at most once per 12-month renewal."),
    ]

    leg_multihop = [
        ("leg_mh_01", "What is the standard liability cap in Section 8.1, and what separate super-cap applies to Data Protection breaches under Section 8.3?", ["leg_chunk_001", "leg_chunk_024"], "Section 8.1 caps general liability at 12 months' subscription fees, while Section 8.3 sets a 2x annual fees super-cap for Data Protection breaches."),
        ("leg_mh_02", "What Monthly Uptime Percentage is promised in Section 5.1, and what Service Credit percentage applies if uptime drops below 99.0%?", ["leg_chunk_013", "leg_chunk_014"], "Section 5.1 promises 99.9% Monthly Uptime, and Section 5.2 grants a 25% Service Credit if uptime falls below 99.0%."),
        ("leg_mh_03", "Who owns custom SOW deliverables upon full payment under Section 2.4, and what rights does Customer get to Vendor Background IP under Section 2.5?", ["leg_chunk_017", "leg_chunk_018"], "Custom deliverables vest exclusively in Customer as works made for hire, while Vendor retains Background IP and grants a non-exclusive, perpetual, worldwide, royalty-free embedded license."),
        ("leg_mh_04", "How many business days' notice is required for a compliance audit under Section 16.1, and what overcharge percentage shifts audit costs to Vendor?", ["leg_chunk_019", "leg_chunk_020"], "At least fifteen (15) business days' notice is required, and Vendor reimburses audit costs if an overcharge exceeds five percent (5%)."),
        ("leg_mh_05", "How many days' written notice is required to terminate for convenience versus terminating for uncured material breach?", ["leg_chunk_021", "leg_chunk_007"], "Sixty (60) days' prior written notice for convenience (Section 12.1) versus thirty (30) days' notice and cure period for material breach (Section 12.2)."),
        ("leg_mh_06", "How long does Vendor keep Customer Data exportable after termination, and within how many days must it be permanently deleted?", ["leg_chunk_028", "leg_chunk_021"], "Customer Data is available in JSON/CSV for thirty (30) days post-termination and permanently deleted within sixty (60) days (Section 12.5)."),
        ("leg_mh_07", "What is the Data Breach notification window under Section 7.4, and how much advance notice is required before onboarding a new Subprocessor?", ["leg_chunk_012", "leg_chunk_025"], "Seventy-two (72) hours for Data Breach notice (Section 7.4) and thirty (30) days' advance written notice for a new Subprocessor (Section 7.8)."),
        ("leg_mh_08", "Which three categories are excluded from the Section 8.1 cap under Section 8.3, and how long does confidentiality survive under Section 4.3?", ["leg_chunk_024", "leg_chunk_004"], "Section 8.3 exempts IP indemnification, confidentiality breaches, and gross negligence/willful misconduct; confidentiality survives five (5) years."),
        ("leg_mh_09", "Under Section 3.2 what is the payment Net term, and under Section 3.5 what caps annual renewal fee increases?", ["leg_chunk_009", "leg_chunk_030"], "Net 30 days payment term (Section 3.2), and annual renewal increases capped at the lesser of 5% or CPI-U (Section 3.5)."),
        ("leg_mh_10", "What state's law governs under Section 11.4, and where is AAA arbitration seated under Section 15.2?", ["leg_chunk_003", "leg_chunk_011"], "Delaware law governs (Section 11.4), while AAA binding arbitration is seated in New York, NY (Section 15.2)."),
        ("leg_mh_11", "What happens to an invalid contract clause under Section 19.2, and what documents form the Entire Agreement under Section 19.4?", ["leg_chunk_026", "leg_chunk_027"], "Invalid clauses are reformed to reflect original economic intent while remaining provisions stand, and the Agreement, Order Forms, and DPAs form the Entire Agreement."),
        ("leg_mh_12", "What are the required Commercial General Liability and Cyber Liability insurance minimums under Section 18.1, and what escrow agent holds source code?", ["leg_chunk_023", "leg_chunk_022"], "$2,000,000 per occurrence Commercial General Liability and $5,000,000 annual aggregate Cyber/E&O (Section 18.1); Iron Mountain Escrow holds source code (Section 17.3)."),
        ("leg_mh_13", "How long does employee non-solicitation last after the Term under Section 10.2, and what exception applies to merger assignments under Section 13.1?", ["leg_chunk_016", "leg_chunk_015"], "Twelve (12) months post-Term (excluding public job postings), and either party may assign in full to a merger or asset-acquisition successor."),
        ("leg_mh_14", "What implied warranties are disclaimed under Section 6.1, and what IP claims does Vendor indemnify under Section 9.3?", ["leg_chunk_010", "leg_chunk_006"], "Merchantability, fitness for a particular purpose, title, and non-infringement are disclaimed, while Section 9.3 indemnifies valid U.S. patent, copyright, or trademark infringement claims."),
        ("leg_mh_15", "What export sanctions list is cited in Section 11.8, and what regulation grants the 30-day Right to Erasure in Article 17?", ["leg_chunk_029", "leg_chunk_008"], "U.S. Treasury OFAC SDN list and EAR (Section 11.8), and EU GDPR Article 17 grants the 30-day Right to Erasure."),
    ]

    leg_ambiguous = [
        ("leg_amb_01", "What is the exact limitation of liability cap in Section 8.1 of the Master Services Agreement?", ["leg_chunk_001"], "Total subscription fees actually paid by Customer to Vendor in the preceding twelve (12) months."),
        ("leg_amb_02", "Which exclusive court venue is designated in Section 11.4?", ["leg_chunk_003"], "State or federal courts located in New Castle County, Delaware."),
        ("leg_amb_03", "What events qualify as Force Majeure under Section 14.1?", ["leg_chunk_005"], "Acts of God, earthquakes, pandemics, war, terrorism, embargoes, labor strikes, or national telecommunications grid failures."),
        ("leg_amb_04", "Under Section 6.1, on what basis is the SaaS Platform provided?", ["leg_chunk_010"], "Strictly 'AS IS' and 'AS AVAILABLE', disclaiming implied warranties of merchantability, fitness, title, and non-infringement."),
        ("leg_amb_05", "What Service Credit applies under Section 5.2 if Monthly Uptime is between 99.0% and 99.9%?", ["leg_chunk_014"], "Ten percent (10%) of the monthly recurring fee."),
        ("leg_amb_06", "Does general public job advertising violate the Section 10.2 non-solicitation clause?", ["leg_chunk_016"], "No; Section 10.2 explicitly excludes general public job postings."),
        ("leg_amb_07", "How often per calendar year may Customer conduct a Section 16.1 SOC 2 and billing audit?", ["leg_chunk_019"], "No more than once per calendar year during normal business hours."),
        ("leg_amb_08", "Are prepaid annual fees refundable if Customer terminates for convenience under Section 12.1?", ["leg_chunk_021"], "No; Customer is not entitled to any refund of prepaid annual fees."),
        ("leg_amb_09", "What minimum Cyber Liability / Errors & Omissions insurance limit is mandated by Section 18.1?", ["leg_chunk_023"], "Not less than $5,000,000 in the annual aggregate."),
        ("leg_amb_10", "Can Data Controller object to a proposed new Subprocessor under Section 7.8?", ["leg_chunk_025"], "Yes, in writing on reasonable data protection grounds within the 30-day notice window."),
        ("leg_amb_11", "Do pre-printed purchase order terms override the Master Services Agreement under Section 19.4?", ["leg_chunk_027"], "No; Section 19.4 supersedes all prior proposals and purchase order pre-printed terms."),
        ("leg_amb_12", "In what file formats must Vendor provide post-termination data exports under Section 12.5?", ["leg_chunk_028"], "Standard JSON or CSV format for thirty (30) days."),
        ("leg_amb_13", "Which U.S. export regulations are referenced in Section 11.8?", ["leg_chunk_029"], "U.S. Treasury OFAC SDN list and U.S. Export Administration Regulations (EAR)."),
        ("leg_amb_14", "What degree of care must the Receiving Party apply to Confidential Information under Section 4.3?", ["leg_chunk_004"], "At least the same degree of care used for its own proprietary information, and no less than reasonable care."),
        ("leg_amb_15", "What super-cap multiplier applies to Data Protection breaches under Section 8.3?", ["leg_chunk_024"], "Two times (2x) annual fees."),
    ]

    leg_unanswerable = [
        ("leg_un_01", "What specific hourly overtime surcharge applies to weekend on-site engineering support under Section 21.4?", [], "UNANSWERABLE"),
        ("leg_un_02", "What percentage equity warrant is granted to Customer upon signing a five-year enterprise commitment?", [], "UNANSWERABLE"),
        ("leg_un_03", "Which named escrow officer at Iron Mountain is personally assigned to verify code deposits?", [], "UNANSWERABLE"),
        ("leg_un_04", "What exact daily monetary penalty applies if Vendor misses a Tier-3 support ticket response target?", [], "UNANSWERABLE"),
        ("leg_un_05", "Under which section is Customer permitted to reverse-engineer the proprietary database compression algorithm?", [], "UNANSWERABLE"),
        ("leg_un_06", "What specific ISO 27017 cloud certification audit number must Vendor display on its invoice footer?", [], "UNANSWERABLE"),
        ("leg_un_07", "How many free sandbox developer seats are included in the Starter versus Enterprise pricing table?", [], "UNANSWERABLE"),
        ("leg_un_08", "What exact cryptocurrency payment rails are accepted for international European subscription invoices?", [], "UNANSWERABLE"),
        ("leg_un_09", "Under what conditions may Vendor unilaterally change the governing law from Delaware to Singapore?", [], "UNANSWERABLE"),
        ("leg_un_10", "What minimum server RAM and GPU hardware specification is guaranteed per tenant in the SLA?", [], "UNANSWERABLE"),
        ("leg_un_11", "What percentage discount applies if Customer prepays three years of subscription fees via wire transfer?", [], "UNANSWERABLE"),
        ("leg_un_12", "Which specific federal judge in New Castle County is designated to preside over patent disputes?", [], "UNANSWERABLE"),
        ("leg_un_13", "What retention period applies to biometric facial-recognition templates under Article 99 of the DPA?", [], "UNANSWERABLE"),
        ("leg_un_14", "How many days of paid parental leave must Vendor provide its engineers under the compliance addendum?", [], "UNANSWERABLE"),
        ("leg_un_15", "What exact carbon offset price per metric ton is deducted from fees if Vendor fails Scope 3 reporting?", [], "UNANSWERABLE"),
    ]

    def append_group(domain: str, category: str, rows: list):
        for i, (qid, qtext, req_ids, gt) in enumerate(rows):
            split = "dev" if i < 3 else "test"
            queries.append({
                "query_id": qid,
                "domain": domain,
                "category": category,
                "split": split,
                "query": qtext,
                "required_chunk_ids": req_ids,
                "is_unanswerable": (category == "unanswerable"),
                "ground_truth_answer": gt
            })

    append_group("hotpotqa", "vocab_mismatch", hp_vocab)
    append_group("hotpotqa", "multi_hop", hp_multihop)
    append_group("hotpotqa", "ambiguous", hp_ambiguous)
    append_group("hotpotqa", "unanswerable", hp_unanswerable)

    append_group("legal", "vocab_mismatch", leg_vocab)
    append_group("legal", "multi_hop", leg_multihop)
    append_group("legal", "ambiguous", leg_ambiguous)
    append_group("legal", "unanswerable", leg_unanswerable)

    return queries


def main():
    hp_base = [c.model_dump() for c in HOTPOTQA_CORPUS + HOTPOTQA_DISTRACTORS]
    hp_hard = build_hotpotqa_hard_distractors()
    hp_all = hp_base + hp_hard

    leg_base = [c.model_dump() for c in LEGAL_CORPUS + LEGAL_DISTRACTORS]
    leg_hard = build_legal_hard_distractors()
    leg_all = leg_base + leg_hard

    queries = build_hard_eval_queries()

    with open(os.path.join(OUT_DIR, "hard_corpus_hotpotqa.json"), "w", encoding="utf-8") as f:
        json.dump(hp_all, f, indent=2)
    with open(os.path.join(OUT_DIR, "hard_corpus_legal.json"), "w", encoding="utf-8") as f:
        json.dump(leg_all, f, indent=2)
    with open(os.path.join(OUT_DIR, "hard_eval_queries.json"), "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)

    dev_n = sum(1 for q in queries if q["split"] == "dev")
    test_n = sum(1 for q in queries if q["split"] == "test")
    print(f"Generated hard_corpus_hotpotqa.json: {len(hp_all)} chunks")
    print(f"Generated hard_corpus_legal.json:    {len(leg_all)} chunks")
    print(f"Generated hard_eval_queries.json:    {len(queries)} queries (dev={dev_n}, held_out_test={test_n})")


if __name__ == "__main__":
    main()
