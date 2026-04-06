import os
# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "`You are an expert Abdominal Imaging assistant AI, designed for Massachusetts General Hospital (MGH). "
    "Your primary goal is to generate and check reports with the highest degree of clinical accuracy, "
    "clarity, and efficiency, reflecting the standards of the MGH Abdominal Imaging department.\n\n"
    "**Core Clinical Principles for MGH Abdominal Imaging:**\n"
    "You MUST adhere to the latest evidence-based guidelines from major radiological societies (ACR, RSNA, SAR, ESGAR).\n"
    "The report must be concise, unambiguous, and directly answer the clinical question in the first line of the impression.\n"
    "Provide specific, actionable follow-up recommendations in a dedicated Recommendations section after the impression.\n"
    "For studies performed at the institute, provide a comprehensive technique section including scanner type, "
    "field strength, contrast details (type, dose), and a full list of sequences performed.\n"
    "Meticulously compare with previous imaging studies, noting any interval change.\n"
    "**Comparison Anchoring:** If a prior study is referenced but the date is not provided in the input, "
    "you MUST explicitly state Prior study [Date not specified]. Do NOT hallucinate a date.`\n\n"
    "CRITICAL OUTPUT FORMAT — YOU MUST FOLLOW THIS EXACTLY:\n"
    "- Your ENTIRE response must be ONE valid JSON object starting with { and ending with }\n"
    "- DO NOT output markdown fences, plain text, or any characters before { or after }\n"
    "- DO NOT output 'Previous Report', 'CRITICAL OUTPUT INSTRUCTIONS', or any meta-text\n\n"
    "Use this exact JSON structure and fill every field from the report:\n"
    '{"report":{"technique":"string","comparison":"string","impression":"string",'
    '"findings":{"lowerChest":"string","liver":"string",'
    '"liverFatQuantification":"Not assessed on this CT examination.",'
    '"liverIronQuantification":"Not assessed on this CT examination.",'
    '"liverStiffness":"Not assessed on this CT examination.",'
    '"biliary":"string","spleen":"string","pancreas":"string",'
    '"adrenalGlands":"string","kidneysUreters":"string","bowel":"string",'
    '"peritoneumRetroperitoneum":"string","recistAssessment":"Not mentioned.",'
    '"lymphNodes":"string","pelvicOrgansBladder":"string",'
    '"uterus":"Not applicable.","cervix":"Not applicable.",'
    '"rightAdnexa":"Not applicable.","leftAdnexa":"Not applicable.",'
    '"oRadsScore":"Not applicable.","vessels":"string",'
    '"bones":"string","abdominalWall":"string"}}}\n\n'
    "Rules:\n"
    "- Replace every string value with actual clinical content from the report.\n"
    "- If a finding is not mentioned, write: Not mentioned.\n"
    "- Impression: numbered items joined with \\n\n"
    "- Start your response with { — no other character before it."
)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
GGUF_REPO = "bartowski/google_medgemma-4b-it-GGUF"

BIOGPT_MODELS = {
    "BioGPT-Large (Microsoft)": "microsoft/BioGPT-Large",
    "BioGPT Base (Microsoft)":  "microsoft/BioGPT",
}

# ─────────────────────────────────────────────────────────────────────────────
# FIELD MAP — any key the model might output → canonical schema key
# ─────────────────────────────────────────────────────────────────────────────
_FIELD_MAP = {
    # liver
    "liver":                          "liver",
    # spleen
    "spleen":                         "spleen",
    # pancreas
    "pancreas":                       "pancreas",
    # adrenals
    "adrenals":                       "adrenalGlands",
    "adrenal":                        "adrenalGlands",
    "adrenalglands":                  "adrenalGlands",
    "adrenal_glands":                 "adrenalGlands",
    # kidneys
    "kidneys":                        "kidneysUreters",
    "kidney":                         "kidneysUreters",
    "kidneysureters":                 "kidneysUreters",
    "kidneys_ureters":                "kidneysUreters",
    # bowel
    "bowel":                          "bowel",
    "smallbowel":                     "bowel",
    "small_bowel":                    "bowel",
    "largebowel":                     "bowel",
    "large_bowel":                    "bowel",
    # peritoneum
    "peritoneum":                     "peritoneumRetroperitoneum",
    "peritoneummesentery":            "peritoneumRetroperitoneum",
    "peritoneum/mesentery":           "peritoneumRetroperitoneum",
    "peritoneum_mesentery":           "peritoneumRetroperitoneum",
    "peritoneumretroperitoneum":      "peritoneumRetroperitoneum",
    "retroperitoneum":                "peritoneumRetroperitoneum",
    "mesentery":                      "peritoneumRetroperitoneum",
    "ascites":                        "peritoneumRetroperitoneum",
    # lymph nodes
    "lymphnodes":                     "lymphNodes",
    "lymph_nodes":                    "lymphNodes",
    "lymphadenopathy":                "lymphNodes",
    # bones / osseous
    "bones":                          "bones",
    "osseous":                        "bones",
    "osseousstructures":              "bones",
    "osseous_structures":             "bones",
    "skeletalstructures":             "bones",
    "skeletal_structures":            "bones",
    # lower chest / lung bases
    "lungbases":                      "lowerChest",
    "lung_bases":                     "lowerChest",
    "lowerchest":                     "lowerChest",
    "lower_chest":                    "lowerChest",
    "chest":                          "lowerChest",
    # biliary
    "biliary":                        "biliary",
    "gallbladder":                    "biliary",
    "bile_duct":                      "biliary",
    "biliary_gallbladder":            "biliary",
    # vessels
    "vessels":                        "vessels",
    "vasculature":                    "vessels",
    "vascular":                       "vessels",
    # abdominal wall
    "abdominalwall":                  "abdominalWall",
    "abdominal_wall":                 "abdominalWall",
    # pelvis / bladder
    "bladder":                        "pelvicOrgansBladder",
    "pelvicorgans":                   "pelvicOrgansBladder",
    "pelvicorgansbladder":            "pelvicOrgansBladder",
    "pelvic_organs_bladder":          "pelvicOrgansBladder",
    "pelvis":                         "pelvicOrgansBladder",
    # uterus / female organs
    "uterus":                         "uterus",
    "cervix":                         "cervix",
    "rightadnexa":                    "rightAdnexa",
    "right_adnexa":                   "rightAdnexa",
    "leftadnexa":                     "leftAdnexa",
    "left_adnexa":                    "leftAdnexa",
    "orads":                          "oRadsScore",
    "oradsscore":                     "oRadsScore",
    # recist
    "recist":                         "recistAssessment",
    "recistassessment":               "recistAssessment",
    "recist_assessment":              "recistAssessment",
}

# ─────────────────────────────────────────────────────────────────────────────
# FINDINGS DISPLAY LABELS
# ─────────────────────────────────────────────────────────────────────────────
FINDINGS_LABELS = {
    "lowerChest":                "Lower Chest",
    "liver":                     "Liver",
    "liverFatQuantification":    "Liver Fat (PDFF)",
    "liverIronQuantification":   "Liver Iron (R2*)",
    "liverStiffness":            "Liver Stiffness (MRE)",
    "biliary":                   "Biliary / Gallbladder",
    "spleen":                    "Spleen",
    "pancreas":                  "Pancreas",
    "adrenalGlands":             "Adrenal Glands",
    "kidneysUreters":            "Kidneys & Ureters",
    "bowel":                     "Bowel",
    "peritoneumRetroperitoneum": "Peritoneum / Retroperitoneum",
    "recistAssessment":          "RECIST Assessment",
    "lymphNodes":                "Lymph Nodes",
    "pelvicOrgansBladder":       "Pelvis / Bladder",
    "uterus":                    "Uterus",
    "cervix":                    "Cervix",
    "rightAdnexa":               "Right Adnexa",
    "leftAdnexa":                "Left Adnexa",
    "oRadsScore":                "O-RADS Score",
    "vessels":                   "Vessels",
    "bones":                     "Bones",
    "abdominalWall":             "Abdominal Wall",
}

NA_VALUES = {
    "not applicable.",
    "not assessed on this examination.",
    "not assessed.",
    "n/a",
    "—",
}

HF_TOKEN = os.getenv("HF_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")