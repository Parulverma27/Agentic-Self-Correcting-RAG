"""
Deterministic generator for the Untouched Audit Test Set (64 queries, seed=20261209).
Created AFTER all Stage 3 architecture/keep-revert decisions were frozen, so zero
hyperparameters or keep/revert choices were ever tuned on these queries.

Composition (64 queries total = 32 hotpotqa + 32 legal):
  - vocab_mismatch: 8 per domain (16 total) — fresh paraphrasing & low lexical overlap
  - multi_hop:      8 per domain (16 total) — requires 2 distinct chunks
  - ambiguous:      8 per domain (16 total) — competing distractor entities/clauses
  - unanswerable:   8 per domain (16 total) — plausible in-domain missing facts (abstain)
"""
import json
import os
import random

OUT_DIR = os.path.dirname(__file__)
SEED = 20261209


def build_untouched_queries() -> list[dict]:
    hp_vocab = [
        ("u_hp_vm_01", "How many years did the imperial family established by the Colosseum's initiator hold power in Rome?", ["hp_chunk_002"], "The Flavian dynasty founded by Vespasian governed the Roman Empire for 27 years."),
        ("u_hp_vm_02", "Which national frontier passes right over the highest peak on the planet?", ["hp_chunk_005"], "The international border between China (Tibet Autonomous Region) and Nepal runs directly across Mount Everest's summit."),
        ("u_hp_vm_03", "In what compartment of a plant cell does the carbon-fixing Calvin cycle take place?", ["hp_chunk_008"], "The Calvin cycle takes place in the stroma of chloroplasts."),
        ("u_hp_vm_04", "Which 2009 box-office hit did the Canadian filmmaker behind the 11-Oscar ocean-liner drama also direct?", ["hp_chunk_009"], "James Cameron also directed Avatar (2009)."),
        ("u_hp_vm_05", "In what year was the Nobel Prize in Chemistry conferred for developing RNA-guided bacterial gene editing?", ["hp_chunk_015"], "Emmanuelle Charpentier and Jennifer Doudna won the 2020 Nobel Prize in Chemistry for CRISPR-Cas9."),
        ("u_hp_vm_06", "Which astronaut remained in lunar orbit inside Command Module Columbia during the July 1969 touchdown?", ["hp_chunk_016"], "Michael Collins orbited above in Command Module Columbia."),
        ("u_hp_vm_07", "Inside which room of a French royal palace was the 1919 peace settlement ending the First World War signed?", ["hp_chunk_018"], "The Treaty of Versailles was signed in the Hall of Mirrors at the Palace of Versailles."),
        ("u_hp_vm_08", "Which goods and religious tradition traveled along the Han-era overland network linking Chang'an to the Mediterranean?", ["hp_chunk_030"], "The Silk Road facilitated the exchange of silk, spices, paper, and Buddhism."),
    ]

    hp_multihop = [
        ("u_hp_mh_01", "In what year was the Flavian Amphitheatre finished, and what fiscal change is credited to the emperor who commissioned it?", ["hp_chunk_001", "hp_chunk_002"], "It was completed in AD 80 under Titus, and Vespasian reformed the imperial fiscal system."),
        ("u_hp_mh_02", "What electromechanical device did Alan Turing design during WWII, and in which English county did his workplace stand?", ["hp_chunk_003", "hp_chunk_004"], "Turing devised the Bombe at Bletchley Park in Milton Keynes, Buckinghamshire."),
        ("u_hp_mh_03", "On what date did Hillary and Norgay reach the summit of Earth's tallest peak, and which two countries share its summit border?", ["hp_chunk_005", "hp_chunk_006"], "They summited on 29 May 1953, and the China (Tibet)-Nepal border crosses Mount Everest's summit."),
        ("u_hp_mh_04", "What sugar stores chemical energy produced by photoautotrophs, and which pigment inside double-membrane plant organelles captures light?", ["hp_chunk_007", "hp_chunk_008"], "Glucose molecules store the chemical energy, and chlorophyll inside chloroplasts absorbs light."),
        ("u_hp_mh_05", "How many Academy Awards did James Cameron's 1997 disaster film win, and from which English port did the real liner depart?", ["hp_chunk_009", "hp_chunk_010"], "Titanic (1997) won eleven Academy Awards, and RMS Titanic departed from Southampton."),
        ("u_hp_mh_06", "How long is the waterway connecting the Atlantic and Pacific across Panama, and in what year did the United States assume control of building it?", ["hp_chunk_013", "hp_chunk_014"], "The Panama Canal is 82 kilometres (51 miles) long, and the United States took over in 1904."),
        ("u_hp_mh_07", "From which launch site did Apollo 11 lift off on July 16, 1969, and what agency developed its super heavy-lift booster in Alabama?", ["hp_chunk_016", "hp_chunk_017"], "Apollo 11 launched from Kennedy Space Center atop a Saturn V developed by NASA in Huntsville, Alabama."),
        ("u_hp_mh_08", "On what rocket was the infrared observatory launched in December 2021, and which spectral bands does the 540-km-altitude Hubble telescope mainly observe?", ["hp_chunk_021", "hp_chunk_022"], "JWST launched on an Ariane 5 rocket, while Hubble observes primarily in ultraviolet and visible light."),
    ]

    hp_ambiguous = [
        ("u_hp_amb_01", "Which Roman ruler finished the amphitheatre situated east of the Roman Forum?", ["hp_chunk_001"], "Titus completed the Roman Colosseum in AD 80."),
        ("u_hp_amb_02", "For which British intelligence agency did Alan Turing work during World War II?", ["hp_chunk_003"], "The Government Code and Cypher School (GC&CS) at Bletchley Park."),
        ("u_hp_amb_03", "Which organisms besides terrestrial plants perform light-driven glucose synthesis releasing oxygen?", ["hp_chunk_007"], "Algae and cyanobacteria, in addition to plants."),
        ("u_hp_amb_04", "Which two radioactive elements earned Marie Curie her second Nobel Prize in 1911?", ["hp_chunk_011"], "Radium and polonium."),
        ("u_hp_amb_05", "How many delegates met at the Mount Washington Hotel in July 1944?", ["hp_chunk_019"], "730 delegates from 44 Allied nations."),
        ("u_hp_amb_06", "Which mold species inhibited Staphylococcus growth in Alexander Fleming's 1928 observation?", ["hp_chunk_023"], "Penicillium notatum."),
        ("u_hp_amb_07", "For what technical contribution did Alan Perlis receive the first ACM Turing Award in 1966?", ["hp_chunk_028"], "Compiler construction."),
        ("u_hp_amb_08", "In which German city did Johannes Gutenberg print the 42-line Bible in the 1450s?", ["hp_chunk_025"], "Mainz, Germany."),
    ]

    hp_unanswerable = [
        ("u_hp_un_01", "How many enslaved laborers died during the eight-year construction of the Flavian Amphitheatre?", [], "UNANSWERABLE"),
        ("u_hp_un_02", "What exact rotor wiring sequence did the German Wehrmacht use on Enigma machines in May 1943?", [], "UNANSWERABLE"),
        ("u_hp_un_03", "What was the barometric pressure recorded at Camp IV on Mount Everest on 29 May 1953?", [], "UNANSWERABLE"),
        ("u_hp_un_04", "How many lifeboats remained unlaunched on the starboard deck of RMS Titanic at 2:00 AM?", [], "UNANSWERABLE"),
        ("u_hp_un_05", "What exact salary in French francs did the University of Paris pay Marie Curie in 1906?", [], "UNANSWERABLE"),
        ("u_hp_un_06", "How many cubic yards of basalt rock were blasted out of the Culebra Cut during 1910?", [], "UNANSWERABLE"),
        ("u_hp_un_07", "What total dry mass in kilograms did the Apollo 11 Command Module Columbia have at splashdown?", [], "UNANSWERABLE"),
        ("u_hp_un_08", "How many surviving copies of the Gutenberg Bible are currently held in libraries in Japan?", [], "UNANSWERABLE"),
    ]

    leg_vocab = [
        ("u_leg_vm_01", "When an invoice goes past due without dispute, what currency must Customer pay in and how many days is the base payment window?", ["leg_chunk_009"], "Customer must pay in U.S. Dollars within thirty (30) days of the invoice date (Net 30) under Section 3.2."),
        ("u_leg_vm_02", "Which types of IP infringement claims trigger Vendor's third-party defense duty under the Software License Agreement?", ["leg_chunk_006"], "Claims alleging direct infringement of a valid United States patent, copyright, or registered trademark under Section 9.3."),
        ("u_leg_vm_03", "If cloud availability dips to 99.5% for a month, what billing credit percentage can Customer claim as its exclusive remedy?", ["leg_chunk_014"], "Ten percent (10%) of the monthly recurring fee under Section 5.2."),
        ("u_leg_vm_04", "What kind of license does Customer receive to use Vendor's pre-existing code libraries embedded inside SOW deliverables?", ["leg_chunk_018"], "A non-exclusive, perpetual, worldwide, royalty-free license solely as embedded in the Deliverables under Section 2.5."),
        ("u_leg_vm_05", "What professional credential must the external auditor hold when reviewing Vendor's billing and SOC 2 records?", ["leg_chunk_019"], "An independent certified public accountant (CPA) under Section 16.1."),
        ("u_leg_vm_06", "Who pays the expenses of a compliance audit when billing discrepancies are 3% or less?", ["leg_chunk_020"], "Customer bears all costs and expenses unless an overcharge exceeds five percent (5%) under Section 16.2."),
        ("u_leg_vm_07", "How does the contract handle a clause struck down by a court as unenforceable?", ["leg_chunk_026"], "Remaining provisions stay in full force and the invalid provision is reformed to the minimum extent needed to reflect original economic intent (Section 19.2)."),
        ("u_leg_vm_08", "Which federal government restrictions bar exporting the Licensed Software to embargoed regions?", ["leg_chunk_029"], "The U.S. Treasury OFAC SDN list and U.S. Export Administration Regulations (EAR) under Section 11.8."),
    ]

    leg_multihop = [
        ("u_leg_mh_01", "Are lost goodwill and punitive damages recoverable under Section 8.2, and does the Section 8.1 cap limit gross negligence under Section 8.3?", ["leg_chunk_002", "leg_chunk_024"], "No; Section 8.2 excludes lost goodwill and punitive damages, and Section 8.3 exempts gross negligence or willful misconduct from the Section 8.1 cap."),
        ("u_leg_mh_02", "Which state's courts hold exclusive venue under Section 11.4, and what arbitration rules govern disputes under Section 15.2?", ["leg_chunk_003", "leg_chunk_011"], "State or federal courts in New Castle County, Delaware (Section 11.4), and AAA Commercial Arbitration Rules (Section 15.2)."),
        ("u_leg_mh_03", "Does Force Majeure excuse unpaid fees under Section 14.1, and what monthly late-interest rate applies to overdue balances under Section 3.2?", ["leg_chunk_005", "leg_chunk_009"], "No; Section 14.1 excludes payment obligations, and Section 3.2 charges the lesser of 1.5% per month (18% per annum) or the maximum usury rate."),
        ("u_leg_mh_04", "How many days must a Data Processor wait at most before reporting a Security Incident under Section 7.4, and within how many calendar days must GDPR Article 17 erasure occur?", ["leg_chunk_012", "leg_chunk_008"], "Seventy-two (72) hours for Security Incident notice (Section 7.4) and no more than thirty (30) calendar days for GDPR Article 17 erasure."),
        ("u_leg_mh_05", "How much advance notice is required for scheduled cloud maintenance under Section 5.1, and what Service Credit applies if uptime stays between 99.0% and 99.9% under Section 5.2?", ["leg_chunk_013", "leg_chunk_014"], "At least forty-eight (48) hours advance notice (Section 5.1), and a ten percent (10%) Service Credit (Section 5.2)."),
        ("u_leg_mh_06", "Who retains ownership of generic software libraries under Section 2.5, and under what bankruptcy filing does Iron Mountain release escrowed source code under Section 17.3?", ["leg_chunk_018", "leg_chunk_022"], "Vendor retains sole ownership of Pre-Existing Background IP (Section 2.5), and Iron Mountain releases code upon Chapter 7 bankruptcy liquidation or >45 consecutive days without commercial support (Section 17.3)."),
        ("u_leg_mh_07", "What minimum Commercial General Liability coverage per occurrence is required under Section 18.1, and how many consecutive days without support triggers source-code escrow release under Section 17.3?", ["leg_chunk_023", "leg_chunk_022"], "At least $2,000,000 per occurrence (Section 18.1), and more than forty-five (45) consecutive days without commercial support (Section 17.3)."),
        ("u_leg_mh_08", "How many days' advance notice is required before adding a new Subprocessor under Section 7.8, and how many days after termination does Vendor permanently delete Customer Data under Section 12.5?", ["leg_chunk_025", "leg_chunk_028"], "At least thirty (30) days' advance written notice (Section 7.8), and permanent deletion within sixty (60) days post-termination (Section 12.5)."),
    ]

    leg_ambiguous = [
        ("u_leg_amb_01", "What types of indirect losses are disclaimed under Section 8.2?", ["leg_chunk_002"], "Lost profits, loss of revenue, loss of data, loss of goodwill, and indirect, special, incidental, exemplary, punitive, or consequential damages."),
        ("u_leg_amb_02", "What cure period applies after written notice of a material covenant breach under Section 12.2?", ["leg_chunk_007"], "Thirty (30) days."),
        ("u_leg_amb_03", "Where must AAA binding arbitration proceedings under Section 15.2 take place?", ["leg_chunk_011"], "New York, NY."),
        ("u_leg_amb_04", "Can either party assign the Master Services Agreement without consent during a full asset acquisition under Section 13.1?", ["leg_chunk_015"], "Yes, to a successor in connection with a merger or acquisition of substantially all assets."),
        ("u_leg_amb_05", "When does ownership of custom Statement of Work inventions vest in Customer under Section 2.4?", ["leg_chunk_017"], "Upon full payment of all applicable fees."),
        ("u_leg_amb_06", "What audit overcharge threshold forces Vendor to reimburse Customer's audit expenses under Section 16.2?", ["leg_chunk_020"], "Exceeding five percent (5%) of the invoiced fees for the audited period."),
        ("u_leg_amb_07", "How often can Vendor apply a subscription fee increase under Section 3.5?", ["leg_chunk_030"], "No more than once per twelve (12) month renewal period, capped at the lesser of 5% or CPI-U."),
        ("u_leg_amb_08", "Which party bears the cost of maintaining Commercial General Liability and Cyber insurance under Section 18.1?", ["leg_chunk_023"], "Vendor, at its sole expense."),
    ]

    leg_unanswerable = [
        ("u_leg_un_01", "What exact hourly rate applies to custom enterprise onboarding workshops in Exhibit C?", [], "UNANSWERABLE"),
        ("u_leg_un_02", "Which European supervisory authority is named as Vendor's Lead Supervisory Authority in Schedule 4?", [], "UNANSWERABLE"),
        ("u_leg_un_03", "What percentage of annual subscription fees is placed into an escrow reserve for SLA outages?", [], "UNANSWERABLE"),
        ("u_leg_un_04", "How many days after contract signature must Vendor deliver a penetration-test executive summary?", [], "UNANSWERABLE"),
        ("u_leg_un_05", "What exact liquidated damages amount per leaked record is mandated under Section 7.9?", [], "UNANSWERABLE"),
        ("u_leg_un_06", "Which third-party cloud hosting regions in South America are guaranteed for data residency?", [], "UNANSWERABLE"),
        ("u_leg_un_07", "What minimum number of dedicated account managers must Vendor assign to Customer?", [], "UNANSWERABLE"),
        ("u_leg_un_08", "What early-payment discount percentage applies if Customer pays invoices within ten (10) days?", [], "UNANSWERABLE"),
    ]

    queries: list[dict] = []

    def append_group(domain: str, category: str, rows: list):
        for qid, qtext, req_ids, gt in rows:
            queries.append({
                "query_id": qid,
                "domain": domain,
                "category": category,
                "split": "untouched_test",
                "query": qtext,
                "required_chunk_ids": req_ids,
                "is_unanswerable": (category == "unanswerable"),
                "ground_truth_answer": gt,
            })

    append_group("hotpotqa", "vocab_mismatch", hp_vocab)
    append_group("hotpotqa", "multi_hop", hp_multihop)
    append_group("hotpotqa", "ambiguous", hp_ambiguous)
    append_group("hotpotqa", "unanswerable", hp_unanswerable)
    append_group("legal", "vocab_mismatch", leg_vocab)
    append_group("legal", "multi_hop", leg_multihop)
    append_group("legal", "ambiguous", leg_ambiguous)
    append_group("legal", "unanswerable", leg_unanswerable)

    rng = random.Random(SEED)
    rng.shuffle(queries)
    return queries


def main():
    queries = build_untouched_queries()

    # Verify zero overlap with existing hard_eval_queries.json and valid chunk IDs
    existing_path = os.path.join(OUT_DIR, "hard_eval_queries.json")
    existing = json.load(open(existing_path, encoding="utf-8"))
    existing_texts = {q["query"].strip().lower() for q in existing}
    existing_ids = {q["query_id"] for q in existing}

    hp_ids = {c["chunk_id"] for c in json.load(open(os.path.join(OUT_DIR, "hard_corpus_hotpotqa.json"), encoding="utf-8"))}
    leg_ids = {c["chunk_id"] for c in json.load(open(os.path.join(OUT_DIR, "hard_corpus_legal.json"), encoding="utf-8"))}

    for q in queries:
        assert q["query"].strip().lower() not in existing_texts, f"Duplicate query text: {q['query']}"
        assert q["query_id"] not in existing_ids, f"Duplicate query id: {q['query_id']}"
        valid_pool = hp_ids if q["domain"] == "hotpotqa" else leg_ids
        for rid in q["required_chunk_ids"]:
            assert rid in valid_pool, f"Missing chunk_id {rid} in {q['domain']}"

    out_path = os.path.join(OUT_DIR, "untouched_eval_queries.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)

    by_cat = {}
    for q in queries:
        by_cat[q["category"]] = by_cat.get(q["category"], 0) + 1
    print(f"Generated {out_path}: {len(queries)} queries (seed={SEED}), by_category={by_cat}, zero overlap verified.")


if __name__ == "__main__":
    main()
