# SafeHer AI — Milestone 10-A: Real-World Dataset Discovery & Feasibility Audit

**Date:** 2026-12-23 · **Type:** Research only — no code, schema, data or model changes
**Geography of interest:** Vijayawada, Andhra Pradesh, India (~16.5062, 80.6480 research bbox)

---

## 1. Executive summary

We investigated **20 candidate data sources** across government, academic,
geospatial and community categories. The central finding is stark and must be
stated plainly:

> **No publicly accessible dataset exists that contains genuine,
> geolocated, incident-level public-safety records for Vijayawada.**

What does exist, verified:

- **Aggregate official statistics** for Vijayawada — NCRB "Crime in India"
  city-wise tables (verified rows for Vijayawada in Table 1B.4, 2023) and
  MoRTH road-accident summaries. These are counts per crime head per city —
  **no coordinates, no individual incidents, no timestamps finer than a
  year**. Useful as context/priors, never as training rows.
- **Incident-level datasets exist elsewhere** (US municipal police portals,
  Hollaback, SafetiPin, SafeCity) but either cover other geographies,
  require permission, or lack Vijayawada coverage (SafetiPin's own
  `cities.csv` contains **zero** Andhra Pradesh cities — verified).
- **Infrastructure data** (OSM, already in use) is the strongest genuine
  local asset; `lit` tagging is essentially absent in our research bbox
  (all 2,007 edges `is_lit=false` reflects missing OSM tags, not unlit
  roads). Mapillary has only sparse community-contributed coverage in
  Vijayawada.

**Decision: CONDITIONAL GO** — proceed to a data-acquisition phase built
around (a) the consent-based community pilot, (b) permission requests to
research datasets for methodology/transfer learning, and (c) OSM
infrastructure enrichment. **Supervised incident classification is NOT
currently feasible** and must be postponed until genuine labelled data
exists.

---

## 2. Research methodology

1. Web search across government portals (NCRB, data.gov.in, MoRTH,
   ap.data.gov.in, APSAC, eCourts), academic repositories (World Bank
   microdata, UNC SafeCity, Right To Be/Hollaback, published papers), and
   open geospatial sources (OSM taginfo, Geofabrik, Mapillary).
2. Direct verification where possible: downloaded `safetipin.com/cities.csv`
   and confirmed absence of Andhra Pradesh; fetched NCRB Table 1B.4 PDF via
   OpenCity mirror and confirmed Vijayawada rows; inspected repository
   contents (reclaimchennai/NCRB, CrimeDataset, hollaback-incidents).
3. Live Overpass queries for Vijayawada `lit` coverage were attempted but
   the public endpoints returned errors/rate-limits — OSM lighting coverage
   is therefore assessed from our own ingested data + India-wide taginfo
   statistics (lit key: ~27k objects India-wide) instead. Marked
   **partially verified**.
4. No datasets were downloaded into the project; no training performed.

*Verified vs assumed is marked per source below.*

---

## 3. Official government datasets investigated

| # | Source | Publisher | Access | Format | Geography | Granularity | Coordinates | Verdict |
|---|---|---|---|---|---|---|---|---|
| G1 | Crime in India (annual, 1953–2024) | NCRB, MHA | Public — ncrb.gov.in PDFs/XLS; mirrored CSV/Parquet at reclaimchennai/NCRB (26.9M figures, sum-checked) | PDF/XLS/CSV/Parquet | India → state → **city (34 metro cities incl. Vijayawada)** | Aggregate counts per crime head per city per year | **None** | Contextual only |
| G2 | Crime in India catalog entries | data.gov.in OGD (NDSAP license) | Public — "Zip Download" per catalog page | ZIP (PDF/XLS) | India/state/city tables | Aggregate | None | Contextual only |
| G3 | Accidental Deaths & Suicides in India (ADSI) | NCRB | Public — same channels | PDF/XLS/CSV | State/district | Aggregate | None | Contextual only |
| G4 | Road Accidents in India (2024, 2022, annual series) | MoRTH via data.gov.in | Public — catalog API + downloads | PDF/XLS/CSV | State/UT/**city-wise** accident counts | Aggregate | None | Contextual only (road_hazard adjacent) |
| G5 | State/UT/City-wise road accidents 2023 | data.gov.in resource | Public | Table | State/UT/city | Aggregate | None | Contextual only |
| G6 | Andhra Pradesh Open Data Portal | Govt of AP / NIC (ap.data.gov.in) | Public portal, GODL-India license; ~7 datasets catalogued (3 fetchable per third-party measurement) | Mixed | Andhra Pradesh | Varies — mostly administrative (mines, RTGS) | Unknown per dataset | **No incident data found** |
| G7 | AP-State SDI / "Police GIS" web app | APSAC (AP Space Applications Center) | Web application, not bulk download; terms discourage commercial use | Web GIS | Andhra Pradesh | Unknown — likely facility layers | N/A | Cannot currently be completed (no export confirmed) |
| G8 | eCourts / AP High Court case status | e-Committee, SCI | Public web search by FIR/case no. | Web | AP | Individual court cases | None usable | Not bulk research data |
| G9 | indiastatdistricts.com Krishna district crime tables | Private aggregator of NCRB data | Public web tables (secondary source) | HTML tables | Krishna district / Vijayawada Metropolitan City | Aggregate per crime head per year | None | Contextual only; secondary source |

**Verified Vijayawada-specific rows (G1/G2):** NCRB Table 1B.4 IPC Crimes
(Crime Head-wise & City-wise) 2023 lists Vijayawada with per-head counts —
e.g., 35 murders (I), 360 deaths due to negligence in road accidents (I),
42 attempt-to-murder (I). Table 1B.3 gives Vijayawada total IPC+SLL:
12,514 cases (2023), rate 839.3/lakh. **These are annual aggregates — they
cannot supervise an incident classifier.**

**Important distinction upheld:** aggregate crime statistics ≠
geolocated incident records. None of G1–G9 provide coordinates,
sub-hour timestamps, or incident narratives.

---

## 4. Academic and research datasets investigated

| # | Dataset | Publisher / authors | Access | Coverage | Period | Methodology | Labels | Licence | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Delhi NCR SafetiPin Safety Audit Data | SafetiPin → World Bank microdata catalog 8299 (via Borker 2016 replication pkg) | **Approval required** (microdata.worldbank.org terms) | Delhi NCR | Nov 2013 – Jan 2016 | 26,560 audits; 9 safety parameters (lighting, openness, visibility, crowd, security, walk path, public transport, safety feeling) | Ordinal 4-pt per parameter | WB terms of use | Contextual/methodology only — Delhi, not Vijayawada; SafetiPin cities.csv shows **no AP cities** |
| A2 | MySafetipin crowdsourced audits (global, 65 cities) | SafetiPin | Proprietary; public reports per city; partner data via agreement | 30–65 cities globally | Ongoing | In-app audits w/ GPS ±5 m + timestamp + gender/age | 9 ordinal parameters | Proprietary | Vijayawada absent (verified cities.csv) |
| A3 | SafeCity sexual-harassment dataset (EMNLP 2018) | Karlekar & Bansal, UNC Chapel Hill — github.com/swkarlekar/safecity | **Permission required** (contact moderators) | India-origin stories (platform was India-focused), global submissions | ~2018 | User-submitted harassment stories, train/dev/test splits | Multi-label: commenting, ogling, groping, etc. | Research-only, permission | Text labels mappable to `harassment`; **geolocation unverified/likely absent**; needs permission |
| A4 | Hollaback! / Right To Be incident stories (~12k; 7.8k+ analyzed) | Right To Be (Hollaback successor) — used in MDPI Appl. Sci. 2021 & ElSherief & Belding UrbanGIS'15 | **Not public** — researchers obtained under collaboration; no open download found | Global (92 cities/32 countries); US-heavy | 2011–2021+ | Self-reported app/web stories w/ lat/lng, timestamp, category | Categories: groping, verbal, stalking, other | NGO data — permission required | Incident-level w/ coords in principle; India coverage tiny/unverified; permission needed |
| A5 | Delhi University Students' Survey 2016 (Safety First) | World Bank microdata catalog 8299 | **Approval required** | Delhi University | 2016 | Survey of 3,948+ students | Harassment experience, travel-safety choices | WB terms | Delhi only; survey not incident-level |
| A6 | Chicago Crime (CLEAR) | City of Chicago Data Portal | Public CSV/SHP/API | Chicago | 2001–present | Police-recorded incidents, block-level geo | ~30 crime types | Public domain-ish (city terms) | **Wrong geography** — methodology reference only |
| A7 | Philadelphia Crime Incidents | OpenDataPhilly | Public CSV/SHP/API | Philadelphia | 2006–present | Incident-level, geocoded | Part I/II crimes | Public | Wrong geography |
| A8 | DC Crime Incidents (ASAP) | MPD / catalog.data.gov | Public CSV | Washington DC | Rolling | Geocoded to block | UCR categories | Public | Wrong geography |
| A9 | SF Police Incident Reports | DataSF | Public | San Francisco | 2018–present | Incident-level geocoded | 300+ codes | Public | Wrong geography |
| A10 | Toronto Community Safety Indicators | Toronto Police Service open data | Public | Toronto | 2014–2025 | ~475k offence/victim records w/ approx. coords | 5 categories | Open licence | Wrong geography |
| A11 | CrimeDataset (year-wise India crime stats) | avinashladdha GitHub (scraped OGD) | Public GitHub | India → state/UT/**city** | 1969– | Aggregated NCRB tables | Crime heads | OGD terms | Aggregates only — same as G1/G2, less authoritative |
| A12 | UNSW thesis dataset (SafetiPin perception modelling) | UNSW Sydney (CC-BY thesis) | Thesis + possibly data | Global SafetiPin cities | — | Crowdsourced safety perception | Perception scores | CC-BY (thesis) | Methodology reference |

**Access status summary:** only the US/Canada municipal portals (A6–A10)
are freely downloadable incident-level data — all outside India.
Every India-relevant incident-level source (A1, A3, A4, A5) requires
permission or is unavailable for bulk download.

---

## 5. Geospatial and infrastructure sources

| # | Source | Status | Relevance to SafeHer |
|---|---|---|---|
| S1 | OpenStreetMap (already integrated) | Verified in production — 818 nodes / 2,007 edge rows | Core graph; **lit tag coverage essentially zero** in research bbox (all edges `is_lit=false` = missing data, confirmed vs India-wide taginfo ~27k lit objects) |
| S2 | Geofabrik India / Andhra Pradesh extracts | Public download (india 1.6 GB, AP 86 MB .pbf) | Fresh OSM tags incl. any `lit`, footway, crossing attributes |
| S3 | OSM India Taginfo | Public | `lit` key: 27,055 objects India-wide — confirms sparsity |
| S4 | Mapillary street-level imagery | Public platform; **sparse Vijayawada coverage** — only scattered community uploads (Swecha CSP projects: Gunadala, Sanath Nagar, Poranki, etc., hundreds of images, not systematic) | M11 feasibility: coverage too sparse/unverified for training; collection would need owner-led capture effort |
| S5 | Safe havens (police/hospital/pharmacy) | Already imported (20 records) | In use |
| S6 | Bhuvan / NRSC / state GIS portals | Exist; bulk download unclear | Unverified — no confirmed downloadable safety-relevant layers |

**Lighting tri-state:** OSM distinguishes `lit=yes/no` only where mapped;
absence must remain `unknown`. SafeHer's current boolean `is_lit`
conflates missing with unlit — the proposed tri-state fix remains valid
and is reinforced by this audit (India-wide lit coverage is minimal).

---

## 6. Local community data feasibility

The only realistic path to genuine Vijayawada incident-level data is the
**consent-based community pilot** already designed in
`research/real_report_collection_protocol.md` (~30 reports). This audit
confirms no shortcut exists:

- No government incident-level open data for Vijayawada.
- No academic dataset covering Vijayawada.
- NGO datasets (Hollaback/Right To Be) have negligible India coverage and
  require permission anyway.
- University/community recruitment in Vijayawada (e.g., VITW and other
  campuses, local NGOs) is feasible but **requires the project owner** —
  Devin cannot contact people, publish forms, or collect data.

---

## 7. Dataset verification table (condensed)

| Dataset | Access verified? | Incident-level? | Vijayawada? | Coords? | Labels verified? | ML-suitable? |
|---|---|---|---|---|---|---|
| NCRB Crime in India city tables | ✅ (PDF/XLS + mirrors) | ❌ aggregate | ✅ counts only | ❌ | ✅ official | Contextual only |
| MoRTH road accidents | ✅ data.gov.in | ❌ aggregate | ✅ city-wise | ❌ | ✅ official | Contextual only |
| ap.data.gov.in | ⚠️ portal live, ~7 datasets | ❌ none found | ✅ portal | — | — | No incident data |
| APSAC Police GIS | ⚠️ app exists, no bulk export verified | Unknown | ✅ | Unknown | Unknown | Cannot complete |
| SafetiPin audits | ✅ cities.csv downloaded | ✅ audit-level | ❌ no AP cities | ✅ ±5 m | ✅ | Wrong geography |
| SafeCity (UNC) | ⚠️ repo exists, permission needed | ✅ story-level | Unverified India stories | Unverified | ✅ paper-documented | Permission + geo unverified |
| Hollaback/Right To Be | ⚠️ no public download found | ✅ story-level | ~0 India | ✅ claimed | ✅ papers | Permission + geo sparse |
| World Bank microdata (DU survey, SafetiPin NCR) | ⚠️ catalog live, approval required | Survey/audit | ❌ Delhi | ✅ | ✅ | Wrong geography |
| US/Canada police portals (Chicago, Philly, DC, SF, Toronto) | ✅ public CSV/SHP | ✅ | ❌ | ✅ | ✅ | Wrong geography — methodology only |
| CrimeDataset GitHub | ✅ repo public | ❌ aggregate | ✅ counts | ❌ | Secondary | Contextual only |
| OSM/Geofabrik | ✅ in production | N/A (infrastructure) | ✅ | ✅ | Community | Infrastructure feature source |
| Mapillary | ✅ platform live | N/A (imagery) | ⚠️ sparse, unverified extent | ✅ | N/A | M11 feasibility only |

*Legend: ✅ verified · ⚠️ partially verified · ❌ confirmed absent*

---

## 8. Category mapping assessment

| Original category (source) | SafeHer category | Confidence | Reason |
|---|---|---|---|
| NCRB "Crimes against women" (aggregate) | harassment / unsafe_area | **not_mappable** | City-level annual count — no incidents, no locations; cannot supervise per-report classification |
| NCRB murder/rape/kidnapping/hurt/cheating/etc. | — | **not_mappable** | Serious crimes ≠ SafeHer's public-space incident taxonomy; aggregate only |
| MoRTH road accidents (aggregate) | road_hazard | **not_mappable** | Accident statistics ≠ road-hazard reports; no geometry |
| SafetiPin lighting parameter | poor_lighting (infrastructure evidence) | contextual | Audit parameter, not an incident; supports M11/tri-state lighting, not report classification |
| SafetiPin openness/visibility/security | unsafe_area (contextual) | contextual | Perception audits, different construct than incident reports |
| SafeCity: commenting/ogling/groping | harassment | high (text) | Direct semantic match — but permission needed and geolocation unverified |
| SafeCity: stalking | stalking | high (text) | Direct match — same caveats |
| Hollaback: groping/verbal | harassment | high | Direct match — permission + sparse India geo |
| Hollaback: stalking | stalking | high | Direct match — same caveats |
| Hollaback: other | — | not_mappable | Undefined catch-all |
| US police UCR categories | — | not_mappable | Different jurisdiction/taxonomy; no defensible mapping |

**Date semantics preserved:** NCRB/MoRTH figures are *publication-year
aggregates*; SafetiPin/Hollaback timestamps are *occurrence or
submission times per platform*; none may be conflated with SafeHer's
`incident_occurred_at` / `created_at` / `verified_at` distinctions.

---

## 9. ML feasibility assessment

**Genuine labelled records available for Vijayawada incident
classification: 0.**

| Factor | Assessment |
|---|---|
| Total genuine labelled records (Vijayawada, incident-level) | **0** |
| Records per class | N/A |
| Class imbalance | N/A — no classes |
| Geographic coverage | None incident-level; aggregate city counts only |
| Temporal coverage | Aggregates annual only |
| Label quality | Official aggregates verified; no incident labels exist |
| Leakage risks | N/A (nothing to train on) |
| Independent eval set | None |

Even setting geography aside, the India-relevant incident-level sources
require permission (SafeCity, Hollaback, World Bank microdata) and have
unverified geolocation — they cannot be assumed usable. The 204 existing
reports remain **synthetic/test/unknown and are excluded from all
supervised training and evaluation** per policy.

**Conclusion: postpone supervised ML (M10 baseline TF-IDF + Logistic
Regression) until the community pilot produces genuine labelled data.**
There is no honest way to train or evaluate an incident classifier today.

---

## 10. Data quality and privacy concerns

- **Aggregate statistics risk misinterpretation** — city-level crime
  counts must never be presented as incident locations or used as
  per-report training signals.
- **Hollaback/SafeCity stories are victim narratives** — even if
  permission were granted, they contain sensitive personal experiences;
  use requires careful anonymisation review and IRB-style ethics
  consideration.
- **SafetiPin audits embed perceived safety, not incidents** — conflating
  perception scores with incident labels would corrupt the taxonomy.
- **Mapillary imagery may capture people/vehicles** — licence is
  CC-BY-SA; privacy review needed before any CV use (M11 gate already
  requires this).
- **OSM `lit` sparsity** — any lighting feature must distinguish
  confirmed-lit / confirmed-unlit / unknown; current boolean is a known
  limitation.

---

## 11. What requires project owner involvement?

1. **Devin can complete independently:** this audit; downloading public
   OGD/NCRB/MoRTH datasets; OSM infrastructure enrichment analysis;
   Mapillary coverage API queries; drafting data-license reviews.
2. **Requires project owner approval:** applying for World Bank microdata
   access; contacting SafeCity/Hollaback/Right To Be for permission;
   deciding retention/deletion policy for any acquired dataset.
3. **Requires project owner participation:** organising the ~30-report
   Vijayawada pilot (recruitment, consent forms, moderator staffing);
   any Mapillary field-capture effort; institutional ethics review if
   academic datasets are sought.
4. **Requires external organisation permission:** World Bank microdata,
   SafeCity (UNC moderators), Hollaback/Right To Be, SafetiPin partner
   data, APSAC data exports.
5. **Cannot currently be completed:** bulk export of AP Police GIS;
   any verified incident-level Vijayawada dataset — none exists publicly.

---

## 12. Recommended data acquisition strategy

1. **Primary: run the consent-based pilot** (`real_report_collection_protocol.md`)
   — it is the only path to genuine Vijayawada incident-level labels.
   Target the ~30 reports, then evaluate whether volume supports a
   TF-IDF/logreg baseline or only rules/embeddings.
2. **Secondary: request permissions** for SafeCity + Hollaback datasets
   for *methodology benchmarking and text-classifier pretraining
   evaluation* — not as Vijayawada training data. Owner approval needed.
3. **Tertiary: NCRB/MoRTH aggregates** as published context statistics
   (e.g., dashboard "reported context", never per-edge features).
4. **Infrastructure:** OSM enrichment (footway/crossing/lit where present,
   tri-state lighting), continued Mapillary coverage assessment for M11.
5. **Do not** scrape social media, contact victims, or fabricate data.

---

## 13. Dataset shortlist ranked by practical suitability

| Rank | Source | Role | Blocker |
|---|---|---|---|
| 1 | Community pilot (self-collected, consent-based) | **Only source of genuine Vijayawada labels** | Owner participation; not started |
| 2 | OSM + Geofabrik extracts | Infrastructure features (already in use) | None — continue enrichment |
| 3 | NCRB Crime in India city tables | Official context statistics | Aggregate only — presentation constraints |
| 4 | MoRTH road accident summaries | Road-safety context | Aggregate only |
| 5 | SafeCity / Hollaback (permission) | Text-classification methodology + possible pretraining eval | Permission; geo unverified; sensitive narratives |
| 6 | SafetiPin audits (if AP expansion or partner access) | Lighting/perception audits | No Vijayawada data today |
| 7 | Mapillary | M11 CV feasibility | Sparse coverage; needs field collection |
| 8 | US/Canada police portals | Methodology reference only | Wrong geography — never train on them for SafeHer claims |

---

## 14. Blockers and unresolved questions

- **Zero genuine incident-level records for Vijayawada** — hard blocker
  for supervised ML.
- SafeCity/Hollaback geolocation quality and India coverage **unverified**
  (would need permission + inspection before any use).
- APSAC Police GIS export capability **unverified** — worth an owner query.
- Whether ap.data.gov.in hosts additional unindexed datasets — portal
  search returned few resources; may warrant manual owner browsing.
- Mapillary actual coverage extent in Vijayawada bbox — API query
  recommended before M11 feasibility conclusions.
- Consent/ethics review requirements for any victim-narrative dataset —
  owner decision.

---

## 15. References

- NCRB Crime in India reports — ncrb.gov.in; machine-readable mirror:
  github.com/reclaimchennai/NCRB (verified table counts)
- data.gov.in catalogs: Crime in India 2021/2022/2023; MoRTH Road
  Accidents in India 2022/2024 — data.gov.in (NDSAP license)
- NCRB Table 1B.4 (city-wise IPC crimes, 2023, Vijayawada rows) —
  data.opencity.in PDF mirror
- ap.data.gov.in — AP Open Government Data Portal (re3data r3d100014456)
- APSAC AP-State SDI / dashboard — apsac.ap.gov.in
- SafetiPin — safetipin.com/cities.csv (downloaded & verified),
  safetipin.com/reports/, World Bank microdata catalog 8299
- SafeCity dataset — github.com/swkarlekar/safecity (EMNLP 2018)
- Hollaback/Right To Be — righttobe.org research PDFs; MDPI Appl. Sci.
  2021, 11(17), 8007
- Delhi University Safety First survey — World Bank microdata 8299
- Municipal portals: data.cityofchicago.org, opendataphilly.org,
  catalog.data.gov (DC), data.sf.gov, Toronto Police open data
- OSM: taginfo.openstreetmap.in (lit key stats), download.geofabrik.de
- Mapillary — mapillary.com (coverage sparse in Vijayawada per public
  contributor posts)

---

## Final decision: **CONDITIONAL GO**

**Evidence:** genuine, verified, downloadable sources exist for
*context* (NCRB/MoRTH aggregates incl. Vijayawada city tables) and
*infrastructure* (OSM). However, **no accessible source provides
genuine incident-level labelled records for Vijayawada**, and every
India-relevant incident-level dataset requires permission or is
unavailable. Supervised ML cannot be honestly attempted today.

**GO** is conditional on: (1) project-owner-led community pilot
producing real consented reports; (2) permission grants for research
datasets if text-classifier benchmarking is wanted; (3) continued OSM
infrastructure enrichment. If the pilot cannot recruit participants,
the honest outcome is **NO-GO for supervised incident ML** — rules-based
extraction and embeddings (M9) remain the ceiling.
