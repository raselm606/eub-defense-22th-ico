# If needed, run once:
# !pip install pandas numpy matplotlib scikit-learn xgboost catboost shap openpyxl

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

#Load Excel File
file_path = "final_defense_1.xlsx"

xls = pd.ExcelFile(file_path)
print("Available sheets:", xls.sheet_names)

df = pd.read_excel(file_path, sheet_name="all_data", dtype=str)
method_ref = pd.read_excel(file_path, sheet_name="reference_method", dtype=str)

print("All data shape:", df.shape)
print("Reference method shape:", method_ref.shape)

display(df.head())
display(method_ref.head())

# ======================================
# cell 1: Clean Column Names
# ======================================
def clean_column_names(dataframe):
    dataframe.columns = (
        dataframe.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return dataframe

df = clean_column_names(df)
method_ref = clean_column_names(method_ref)

rename_map = {
    "write_method_ids": "write_methods_ids",
    "suspicious_method_ids": "suspicious_methods_ids",
    "suspicous_method_ids": "suspicious_methods_ids",
    "suspecious_method_ids": "suspicious_methods_ids",
    "suspicous_hit_count": "suspicious_hit_count",
    "suspecious_hit_count": "suspicious_hit_count",
    "suspicous_write_hits": "suspicious_write_hits",
    "suspecious_write_hits": "suspicious_write_hits",
}

df = df.rename(columns=rename_map)

print("Dataset columns:")
print(df.columns.tolist())

print("\nReference columns:")
print(method_ref.columns.tolist())


# ======================================
# cell 2: #required column check
# ======================================
required_columns = [
    "type",
    "status",
    "liquidity_percentage",
    "liquidity_type",
    "fund_raised_percentage",
    "fund_raised",
    "softcap",
    "hardcap",
    "write_methods",
    "write_methods_ids",
    "write_methods_count",
    "read_methods_count",
    "suspicious_write_hits",
    "suspicious_methods_ids",
    "suspicious_hit_count"
]

available_columns = [col for col in required_columns if col in df.columns]
missing_columns = [col for col in required_columns if col not in df.columns]

print("Available columns:")
print(available_columns)

print("\nMissing columns:")
print(missing_columns)


# ======================================
# cell 3: Numeric Cleaning
# ======================================
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after duplicate removal:", df.shape)

def clean_numeric(value):
    if pd.isna(value):
        return np.nan
    
    value = str(value).strip()
    
    if value.upper() in ["NA", "N/A", "NONE", "NULL", "-", ""]:
        return np.nan
    
    value = value.replace(",", "")
    value = value.replace("%", "")
    
    try:
        return float(value)
    except:
        return np.nan

numeric_columns = [
    "liquidity_percentage",
    "liquidity_type",
    "fund_raised_percentage",
    "fund_raised",
    "softcap",
    "hardcap",
    "write_methods_count",
    "read_methods_count",
    "suspicious_hit_count"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = df[col].apply(clean_numeric)

for col in ["write_methods_count", "read_methods_count", "suspicious_hit_count"]:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# liquidity already 0.85 format. If any row is 85, convert to 0.85
df["liquidity_percentage"] = df["liquidity_percentage"].apply(
    lambda x: x / 100 if pd.notna(x) and x > 1 else x
)

df[numeric_columns].describe()


# ======================================
# cell 4: Status and Chain Cleaning
# ======================================
df["type"] = df["type"].astype(str).str.strip().str.upper()
df["status"] = df["status"].astype(str).str.strip().str.lower()

status_map = {
    "ended": "ended",
    "end": "ended",
    "completed": "ended",
    "success": "ended",
    "successful": "ended",
    "canceled": "canceled",
    "cancelled": "canceled",
    "cancel": "canceled",
    "sale live": "sale_live",
    "sale_live": "sale_live",
    "live": "sale_live",
    "ongoing": "sale_live"
}

df["status_clean"] = df["status"].map(status_map).fillna(df["status"])

print("Chain distribution:")
print(df["type"].value_counts())

print("\nStatus distribution:")
print(df["status_clean"].value_counts())

 
# ======================================
# cell 5: #evm / non evm flag
# ======================================
evm_chains = ["BNB", "ETH", "ETHEREUM", "MATIC", "POLYGON", "ARBITRUM", "BASE"]

df["is_evm"] = df["type"].isin(evm_chains).astype(int)
df["functional_available"] = df["is_evm"]

print("EVM / Non-EVM count:")
print(df["is_evm"].value_counts())

print("\nChain with EVM flag:")
print(df[["type", "is_evm"]].value_counts())


# ======================================
# cell 6: Method Reference Mapping
# ======================================
method_ref = method_ref.rename(columns={
    "id": "method_id",
    "name": "method_name"
})

method_ref["method_id"] = method_ref["method_id"].astype(str).str.strip()
method_ref["method_name"] = method_ref["method_name"].astype(str).str.strip().str.lower()

method_ref["method_id_clean"] = method_ref["method_id"].str.extract(r"(\d+)")
method_ref = method_ref.dropna(subset=["method_id_clean"])
method_ref["method_id_clean"] = method_ref["method_id_clean"].astype(int)

method_id_to_name = dict(zip(method_ref["method_id_clean"], method_ref["method_name"]))

print("Total unique method references:", len(method_id_to_name))
display(method_ref.head())


# ======================================
# cell 7: method tables with refenrence number 
# ======================================
def parse_ids(value):
    if pd.isna(value):
        return []
    
    value = str(value).strip()
    
    if value.upper() in ["NA", "N/A", "NONE", "NULL", "-", ""]:
        return []
    
    ids = re.findall(r"\d+", value)
    return [int(x) for x in ids]

def ids_to_method_names(id_string):
    ids = parse_ids(id_string)
    names = [method_id_to_name.get(i, "") for i in ids]
    names = [name for name in names if name != ""]
    return ", ".join(names)

df["write_method_names_from_ids"] = df["write_methods_ids"].apply(ids_to_method_names)
df["suspicious_method_names_from_ids"] = df["suspicious_methods_ids"].apply(ids_to_method_names)

display(df[[
    "write_methods",
    "write_methods_ids",
    "write_method_names_from_ids",
    "suspicious_write_hits",
    "suspicious_methods_ids",
    "suspicious_method_names_from_ids"
]].head())

#Suspicious Method Categories
# ============================================================
# Cell 9: Suspicious Method Category Flags
# Based on actual method names from reference_method
# ============================================================

def combine_method_text(row):
    texts = []
    cols = [
        "write_methods",
        "suspicious_write_hits",
        "write_method_names_from_ids",
        "suspicious_method_names_from_ids"
    ]
    
    for col in cols:
        if col in row.index and pd.notna(row[col]):
            texts.append(str(row[col]).lower())
    
    return " ".join(texts)


df["combined_method_text"] = df.apply(combine_method_text, axis=1)


# Category patterns are designed from the observed method names
# such as mint, blacklist, setTax, enableTrading, maxWallet,
# excludeFromFee, transferOwnership, addLiquidity, router, pair, etc.

category_patterns = {
    # 1. Mint / supply-changing functions
    "has_mint": [
        r"\bmint\b",
        r"minttoken",
        r"minttokens",
        r"mintto",
        r"mintmany",
        r"mintfor",
        r"mintby",
        r"batchmint",
        r"adminmint",
        r"generatetokens",
        r"issuance",
        r"issue",
        r"setmintable",
        r"setmintlimit",
        r"setmintparameters",
        r"setmaxsupply",
        r"setmaxtotalsupply",
        r"initializemint",
        r"grantmintrole",
        r"revokemintrole",
        r"addminter",
        r"removeminter",
        r"renounceminter",
        r"transfermintership",
        r"acceptmintership"
    ],
    
    # 2. Blacklist / bot / sniper / freeze / redlist functions
    "has_blacklist": [
        r"blacklist",
        r"black_list",
        r"blacklisted",
        r"blacklistwallet",
        r"blacklistaccount",
        r"blacklistaddress",
        r"blacklistmultiple",
        r"blacklistsingle",
        r"unblacklist",
        r"blockbot",
        r"blockbots",
        r"blocksniper",
        r"sniper",
        r"snipers",
        r"bot",
        r"bots",
        r"anti_bot",
        r"antibot",
        r"antiwhale",
        r"antimev",
        r"mev",
        r"redlist",
        r"cheatlist",
        r"freeze",
        r"freezewallet",
        r"unfreezewallet",
        r"deny",
        r"ban",
        r"blockmev",
        r"flagbot",
        r"unflagbot",
        r"manageblacklist",
        r"manage_blacklist",
        r"manage_sniper",
        r"manage_snipers"
    ],
    
    # 3. Pause / disable transfer functions
    "has_pause": [
        r"\bpause\b",
        r"unpause",
        r"paused",
        r"pausetoken",
        r"pausetrading",
        r"pausecontract",
        r"unpausecontract",
        r"pausetransfers",
        r"unpausetransfers",
        r"disabletransfer",
        r"enabletransfer",
        r"disabletrading",
        r"resumetrading",
        r"disablepause",
        r"togglepause",
        r"pausefees"
    ],
    
    # 4. Tax / fee modification functions
    "has_tax_change": [
        r"tax",
        r"taxes",
        r"taxfee",
        r"taxrate",
        r"taxpercent",
        r"taxpercentage",
        r"taxwallet",
        r"taxenabled",
        r"taxstatus",
        r"settax",
        r"changetax",
        r"updatetax",
        r"buytax",
        r"selltax",
        r"transfertax",
        r"fee",
        r"fees",
        r"setfee",
        r"setfees",
        r"changefee",
        r"updatefee",
        r"marketingfee",
        r"liquidityfee",
        r"devfee",
        r"burnfee",
        r"treasuryfee",
        r"rewardfee",
        r"sellfee",
        r"buyfee",
        r"transferfee",
        r"feepercent",
        r"feepercent",
        r"feewallet",
        r"feereceiver",
        r"feerecipient",
        r"set_all_fees",
        r"_set_fees",
        r"disablefee",
        r"enablefee",
        r"removefee",
        r"restoreallfee",
        r"removeallfee"
    ],
    
    # 5. Trading control / launch control functions
    "has_trading_control": [
        r"enabletrading",
        r"enabledtrading",
        r"enabletrade",
        r"enable_trade",
        r"opentrading",
        r"open_trade",
        r"opentrade",
        r"starttrading",
        r"starttrade",
        r"begintrading",
        r"launchtrading",
        r"activatetrading",
        r"tradingenabled",
        r"tradingactive",
        r"tradingopen",
        r"tradingstatus",
        r"settrading",
        r"settradingenabled",
        r"settradingopen",
        r"settradeenabled",
        r"settradingtaxenabled",
        r"toggletrading",
        r"allowtrading",
        r"devenabletrading",
        r"ownerenabletrading",
        r"setupenabletrading",
        r"internalenabletrading",
        r"golive",
        r"go_live",
        r"launch",
        r"finalizelaunch",
        r"manuallaunch",
        r"inittrading",
        r"tradeenable",
        r"tradeenabled",
        r"openorclosetrade",
        r"setpublictrading",
        r"prelaunch",
        r"startpresale",
        r"finalizepresale",
        r"presale"
    ],
    
    # 6. Limit / max transaction / max wallet / cooldown control
    "has_limit_control": [
        r"limit",
        r"limits",
        r"disablelimits",
        r"enablelimits",
        r"removelimits",
        r"restorelimits",
        r"zerolimits",
        r"setlimits",
        r"walletlimit",
        r"maxwallet",
        r"max_wallet",
        r"maxwallettoken",
        r"maxwallettokens",
        r"maxwalletamount",
        r"maxwalletpercent",
        r"maxwalletpercentage",
        r"maxwalletlimit",
        r"maxholding",
        r"maxhold",
        r"maxbalance",
        r"maxtx",
        r"max_tx",
        r"maxtxn",
        r"maxtxamount",
        r"maxtxpercent",
        r"maxtransaction",
        r"maxtransactionamount",
        r"maxbuy",
        r"maxsell",
        r"maxbuyamount",
        r"maxsellamount",
        r"buy_limit",
        r"sell_limit",
        r"buylimit",
        r"selllimit",
        r"txlimit",
        r"transactionlimit",
        r"transactioncooldown",
        r"cooldown",
        r"cooldowntime",
        r"cooldownenabled",
        r"setholdlimit",
        r"settransactionbuylimit",
        r"settransactionselllimit",
        r"setmaxtokenperwallet",
        r"setmaxtokenamountperaddress",
        r"setmaxtokensperwallet",
        r"setmaxtransferamountrate",
        r"setmaxholdingpercentage"
    ],
    
    # 7. Exclude / include / whitelist / exemption functions
    "has_exclude_include": [
        r"exclude",
        r"excluded",
        r"exclusion",
        r"excludefrom",
        r"include",
        r"included",
        r"inclusion",
        r"includefrom",
        r"whitelist",
        r"white_list",
        r"whitelisted",
        r"setwhitelist",
        r"addtowhitelist",
        r"removefromwhitelist",
        r"bulkwhitelist",
        r"unwhitelist",
        r"exempt",
        r"exemption",
        r"feeexempt",
        r"taxexempt",
        r"limitexempt",
        r"txlimitexempt",
        r"walletlimitexempt",
        r"isfeeexempt",
        r"istxlimitexempt",
        r"iswalletlimitexempt",
        r"allowed",
        r"allowtransfer",
        r"allowedtransfer",
        r"setallowed",
        r"addtoexcluded",
        r"removefromexcluded"
    ],
    
    # 8. Ownership / admin / role / privileged access control
    "has_ownership_control": [
        r"owner",
        r"ownership",
        r"transferownership",
        r"renounceownership",
        r"acceptownership",
        r"claimownership",
        r"proposeowner",
        r"changeowner",
        r"setowner",
        r"onlyowner",
        r"admin",
        r"addadmin",
        r"removeadmin",
        r"renounceadmin",
        r"renounceadminship",
        r"setadmin",
        r"changeadmin",
        r"role",
        r"grantrole",
        r"revokerole",
        r"renouncerole",
        r"grantpermission",
        r"revokepermission",
        r"grantallpermissions",
        r"operator",
        r"authorize",
        r"unauthorize",
        r"authorizeoperator",
        r"revokeoperator",
        r"controller",
        r"setcontrollers",
        r"manager",
        r"setmanager",
        r"guardian",
        r"addguardian",
        r"removeguardian",
        r"pauser",
        r"addpauser",
        r"removepauser",
        r"multisig",
        r"governor",
        r"setgovernor",
        r"takeownership",
        r"transferoperator"
    ],
    
    # 9. Liquidity / router / pair / swap / LP control functions
    "has_liquidity_control": [
        r"liquidity",
        r"liquidit",
        r"liquif",
        r"liquify",
        r"addliquidity",
        r"removeliquidity",
        r"liquiditypool",
        r"liquiditypair",
        r"liquiditywallet",
        r"liquidityowner",
        r"liquidityprovider",
        r"liquidityrelease",
        r"manualliquidity",
        r"lp",
        r"lppair",
        r"lpwallet",
        r"lpaddress",
        r"lpburn",
        r"pair",
        r"setpair",
        r"addpair",
        r"removepair",
        r"createpair",
        r"setdexpair",
        r"dexpair",
        r"dexpairs",
        r"marketpair",
        r"router",
        r"setrouter",
        r"setdexrouter",
        r"uniswap",
        r"pancake",
        r"swapandliquify",
        r"swapandliq",
        r"swapback",
        r"manualswap",
        r"toggleswap",
        r"setswap",
        r"swapthreshold",
        r"swaptrigger",
        r"setswapenabled",
        r"setswaprouter",
        r"swapanddistribute",
        r"swapcontracttoken",
        r"swaptrading"
    ]
}


def has_regex_pattern(text, patterns):
    text = str(text).lower()
    for pattern in patterns:
        if re.search(pattern, text):
            return 1
    return 0


for category, patterns in category_patterns.items():
    df[category] = df["combined_method_text"].apply(
        lambda x: has_regex_pattern(x, patterns)
    )


category_cols = list(category_patterns.keys())

category_frequency = df[category_cols].sum().sort_values(ascending=False)

print("Suspicious category frequency:")
display(category_frequency)

display(df[["combined_method_text"] + category_cols].head())


# ============================================================
# Cell 10: Suspicious Severity Score
# ============================================================

df["suspicious_severity_score"] = (
    5 * df["has_mint"] +
    5 * df["has_blacklist"] +
    4 * df["has_pause"] +
    4 * df["has_tax_change"] +
    4 * df["has_liquidity_control"] +
    3 * df["has_trading_control"] +
    3 * df["has_limit_control"] +
    3 * df["has_exclude_include"] +
    2 * df["has_ownership_control"]
)

df["normalized_suspicious_severity"] = df["suspicious_severity_score"] / 33

display(df[[
    "suspicious_severity_score",
    "normalized_suspicious_severity"
]].describe())

print("Severity score value counts:")
display(df["suspicious_severity_score"].value_counts().sort_index())
 

# ============================================================
# Cell 11: Financial Risk Feature Engineering
# Updated logic:
# blank liquidity_percentage = manual liquidity = risky
# ============================================================

# Keep original missing liquidity flag before filling
df["liquidity_missing_flag"] = df["liquidity_percentage"].isna().astype(int)

# Unlimited hardcap flag
df["unlimited_hardcap_flag"] = (
    df["hardcap"].isna() | (df["hardcap"] <= 0)
).astype(int)

# Fund ratio
df["fund_ratio"] = np.where(
    (df["hardcap"].notna()) & (df["hardcap"] > 0),
    df["fund_raised"].fillna(0) / df["hardcap"],
    0
)

# Softcap ratio
df["softcap_ratio"] = np.where(
    (df["softcap"].notna()) & (df["softcap"] > 0),
    df["fund_raised"].fillna(0) / df["softcap"],
    0
)

# Cap gap ratio
df["cap_gap_ratio"] = np.where(
    (df["softcap"].notna()) & (df["softcap"] > 0) &
    (df["hardcap"].notna()) & (df["hardcap"] > 0),
    df["hardcap"] / df["softcap"],
    0
)

df["log_cap_gap"] = np.log1p(df["cap_gap_ratio"])

max_log_cap_gap = df["log_cap_gap"].max()

df["normalized_cap_gap"] = np.where(
    max_log_cap_gap > 0,
    df["log_cap_gap"] / max_log_cap_gap,
    0
)

# Liquidity risk
# If liquidity percentage is blank, risk = 1
# If available, risk = 1 - liquidity percentage
df["liquidity_risk"] = np.where(
    df["liquidity_percentage"].isna(),
    1,
    1 - df["liquidity_percentage"]
)

df["liquidity_risk"] = df["liquidity_risk"].clip(0, 1)

# Manual liquidity flag
# blank liquidity_percentage = manual/risky
# liquidity_type = 0 also manual/risky
df["manual_liquidity_flag"] = np.where(
    (df["liquidity_percentage"].isna()) |
    (df["liquidity_type"] == 0),
    1,
    0
)

# Softcap failure
df["softcap_failed_flag"] = np.where(
    (df["softcap"].notna()) & (df["softcap"] > 0) &
    (df["fund_raised"].fillna(0) < df["softcap"]),
    1,
    0
)

# Oversubscription
df["oversubscription_flag"] = np.where(
    (df["hardcap"].notna()) & (df["hardcap"] > 0) &
    (df["fund_raised"].fillna(0) > df["hardcap"]),
    1,
    0
)

# Low fundraising flag
df["low_fund_flag"] = np.where(df["fund_ratio"] < 0.05, 1, 0)

financial_feature_cols = [
    "fund_ratio",
    "softcap_ratio",
    "cap_gap_ratio",
    "log_cap_gap",
    "normalized_cap_gap",
    "liquidity_missing_flag",
    "liquidity_risk",
    "unlimited_hardcap_flag",
    "oversubscription_flag",
    "low_fund_flag",
    "softcap_failed_flag",
    "manual_liquidity_flag"
]

display(df[financial_feature_cols].describe())

print("Blank liquidity rows treated as manual/risky:")
print(df["liquidity_missing_flag"].value_counts())

print("\nManual liquidity flag distribution:")
print(df["manual_liquidity_flag"].value_counts())

# ============================================================
# cell 11.1: Export Financial Feature Descriptive Statistics
# ============================================================

financial_descriptive_stats = df[financial_feature_cols].describe().T

financial_descriptive_stats.to_csv("financial_feature_descriptive_statistics.csv")
financial_descriptive_stats.to_excel("financial_feature_descriptive_statistics.xlsx")

display(financial_descriptive_stats)

print("Files saved:")
print("financial_feature_descriptive_statistics.csv")
print("financial_feature_descriptive_statistics.xlsx")

# ============================================================
# Cell 12: Financial Risk Score
# ============================================================

df["financial_risk_score"] = (
    0.20 * df["unlimited_hardcap_flag"] +
    0.15 * df["oversubscription_flag"] +
    0.15 * df["low_fund_flag"] +
    0.15 * df["softcap_failed_flag"] +
    0.15 * df["liquidity_risk"] +
    0.10 * df["manual_liquidity_flag"] +
    0.10 * df["normalized_cap_gap"]
)

df["financial_risk_score"] = df["financial_risk_score"].clip(0, 1)

display(df["financial_risk_score"].describe())

# ============================================================
# Cell 13: Functional Risk Score
# ============================================================

df["suspicious_method_ratio"] = (
    df["suspicious_hit_count"].fillna(0) / (df["write_methods_count"].fillna(0) + 1)
)

df["suspicious_method_ratio"] = df["suspicious_method_ratio"].clip(0, 1)

df["write_read_imbalance"] = (
    df["write_methods_count"].fillna(0) / (df["read_methods_count"].fillna(0) + 1)
)

max_wri = df.loc[df["is_evm"] == 1, "write_read_imbalance"].max()

if pd.notna(max_wri) and max_wri > 0:
    df["normalized_write_read_imbalance"] = df["write_read_imbalance"] / max_wri
else:
    df["normalized_write_read_imbalance"] = 0

df["normalized_write_read_imbalance"] = df["normalized_write_read_imbalance"].clip(0, 1)

df["functional_risk_score"] = (
    0.45 * df["normalized_suspicious_severity"] +
    0.35 * df["suspicious_method_ratio"] +
    0.20 * df["normalized_write_read_imbalance"]
)

df["functional_risk_score"] = df["functional_risk_score"].clip(0, 1)

# Non-EVM/Solana functional score = 0
df.loc[df["is_evm"] == 0, "functional_risk_score"] = 0

functional_cols = [
    "suspicious_method_ratio",
    "write_read_imbalance",
    "normalized_write_read_imbalance",
    "suspicious_severity_score",
    "normalized_suspicious_severity",
    "functional_risk_score"
]

display(df[functional_cols].describe())

# ============================================================
# Cell 14: Outcome Risk Score
# ============================================================

def calculate_outcome_risk(row):
    status = row["status_clean"]
    fund_raised = row["fund_raised"] if pd.notna(row["fund_raised"]) else 0
    softcap = row["softcap"] if pd.notna(row["softcap"]) else np.nan
    
    if status == "canceled":
        return 1.00
    
    if status == "ended" and fund_raised == 0:
        return 0.50
    
    if status == "ended" and pd.notna(softcap) and softcap > 0 and fund_raised < softcap:
        return 0.70
    
    if status == "sale_live":
        return 0.30
    
    if status == "ended" and pd.notna(softcap) and softcap > 0 and fund_raised >= softcap:
        return 0.00
    
    return 0.30

df["outcome_risk_score"] = df.apply(calculate_outcome_risk, axis=1)

print("Outcome risk distribution:")
display(df["outcome_risk_score"].value_counts().sort_index())

# ============================================================
# Cell 15: Final Risk Score
# ============================================================

# EVM formula
df["final_risk_score_evm_formula"] = (
    0.45 * df["financial_risk_score"] +
    0.40 * df["functional_risk_score"] +
    0.15 * df["outcome_risk_score"]
)

# Non-EVM formula
df["final_risk_score_nonevm_formula"] = (
    0.80 * df["financial_risk_score"] +
    0.20 * df["outcome_risk_score"]
)

# Hybrid formula
df["functional_risk_adjusted"] = np.where(
    df["functional_available"] == 1,
    df["functional_risk_score"],
    0.50
)

df["final_risk_score_hybrid"] = (
    0.55 * df["financial_risk_score"] +
    0.30 * df["functional_risk_adjusted"] +
    0.15 * df["outcome_risk_score"]
)

# Main final score
df["final_risk_score"] = np.where(
    df["is_evm"] == 1,
    df["final_risk_score_evm_formula"],
    df["final_risk_score_nonevm_formula"]
)

df["final_risk_score"] = df["final_risk_score"].clip(0, 1)

display(df[[
    "financial_risk_score",
    "functional_risk_score",
    "outcome_risk_score",
    "final_risk_score"
]].describe())

# ============================================================
# Cell 16: Risk Label Generation
# ============================================================

def create_3class_label(score):
    if score < 0.34:
        return "Low Risk"
    elif score < 0.67:
        return "Medium Risk"
    else:
        return "High Risk"

df["risk_label_3class"] = df["final_risk_score"].apply(create_3class_label)
df["risk_label_binary"] = np.where(df["final_risk_score"] >= 0.50, 1, 0)

print("3-class risk label distribution:")
display(df["risk_label_3class"].value_counts())

print("Binary risk label distribution:")
display(df["risk_label_binary"].value_counts())

# ============================================================
# Cell 17: Save Feature Engineered Dataset
# ============================================================

df.to_csv("ico_feature_engineered_dataset.csv", index=False)
df.to_excel("ico_feature_engineered_dataset.xlsx", index=False)

print("Saved successfully.")
print("Final shape:", df.shape)

#===========================================
# updatedd result cheeck
#===================================
print("3-class risk label distribution:")
print(df["risk_label_3class"].value_counts())

print("\nBinary risk label distribution:")
print(df["risk_label_binary"].value_counts())

display(df[[
    "financial_risk_score",
    "functional_risk_score",
    "outcome_risk_score",
    "final_risk_score"
]].describe())
 
# # ============================================================
# Cell 18: Thesis Graphs
# ============================================================
def save_bar_chart(series, title, xlabel, ylabel, filename):
    plt.figure(figsize=(8, 5))
    series.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()

# Chain distribution
save_bar_chart(
    df["type"].value_counts(),
    "Dataset Distribution by Blockchain Network",
    "Blockchain Network",
    "Number of ICOs",
    "figure_chain_distribution.png"
)

# Status distribution
save_bar_chart(
    df["status_clean"].value_counts(),
    "ICO Status Distribution",
    "ICO Status",
    "Number of ICOs",
    "figure_status_distribution.png"
)

# Suspicious category frequency
save_bar_chart(
    category_frequency,
    "Suspicious Smart-Contract Function Category Frequency",
    "Suspicious Function Category",
    "Frequency",
    "figure_suspicious_category_frequency.png"
)

# Risk label distribution
risk_order = ["Low Risk", "Medium Risk", "High Risk"]
risk_counts = df["risk_label_3class"].value_counts().reindex(risk_order)

save_bar_chart(
    risk_counts,
    "Risk Label Distribution",
    "Risk Label",
    "Number of ICOs",
    "figure_risk_label_distribution.png"
)

# Final risk score distribution
plt.figure(figsize=(8, 5))
plt.hist(df["final_risk_score"], bins=30)
plt.title("Final Investor Risk Score Distribution")
plt.xlabel("Final Risk Score")
plt.ylabel("Number of ICOs")
plt.tight_layout()
plt.savefig("figure_final_risk_score_distribution.png", dpi=300)
plt.show()

# Financial risk score distribution
plt.figure(figsize=(8, 5))
plt.hist(df["financial_risk_score"], bins=30)
plt.title("Financial Risk Score Distribution")
plt.xlabel("Financial Risk Score")
plt.ylabel("Number of ICOs")
plt.tight_layout()
plt.savefig("figure_financial_risk_score_distribution.png", dpi=300)
plt.show()

# Functional risk score distribution for EVM only
plt.figure(figsize=(8, 5))
plt.hist(df.loc[df["is_evm"] == 1, "functional_risk_score"], bins=30)
plt.title("Functional Risk Score Distribution for EVM ICOs")
plt.xlabel("Functional Risk Score")
plt.ylabel("Number of ICOs")
plt.tight_layout()
plt.savefig("figure_functional_risk_score_distribution.png", dpi=300)
plt.show()

# Liquidity risk distribution
plt.figure(figsize=(8, 5))
plt.hist(df["liquidity_risk"], bins=30)
plt.title("Liquidity Risk Distribution")
plt.xlabel("Liquidity Risk")
plt.ylabel("Number of ICOs")
plt.tight_layout()
plt.savefig("figure_liquidity_risk_distribution.png", dpi=300)
plt.show()

# ============================================================
# Cell 19: Prepare Feature Sets for Three Experiments
# ============================================================
# Log-transformed numeric features
df["log_fund_raised"] = np.log1p(df["fund_raised"].fillna(0))
df["log_softcap"] = np.log1p(df["softcap"].fillna(0))
df["log_hardcap"] = np.log1p(df["hardcap"].fillna(0))

df["log_write_methods_count"] = np.log1p(df["write_methods_count"].fillna(0))
df["log_read_methods_count"] = np.log1p(df["read_methods_count"].fillna(0))
df["log_suspicious_hit_count"] = np.log1p(df["suspicious_hit_count"].fillna(0))

# Chain dummy variables
chain_dummies = pd.get_dummies(df["type"], prefix="chain", drop_first=False)

# Financial-only features
# Used for all ICOs
financial_feature_cols = [
    "fund_raised_percentage",
    "log_fund_raised",
    "log_softcap",
    "log_hardcap",
    "liquidity_percentage",
    "liquidity_missing_flag",
    "liquidity_type",
    "fund_ratio",
    "softcap_ratio",
    "normalized_cap_gap",
    "liquidity_risk",
    "unlimited_hardcap_flag",
    "manual_liquidity_flag",
    "oversubscription_flag",
    "low_fund_flag",
    "softcap_failed_flag"
]

financial_feature_cols = [col for col in financial_feature_cols if col in df.columns]

X_financial = df[financial_feature_cols].copy()
X_financial = pd.concat([X_financial, chain_dummies], axis=1)
X_financial = X_financial.fillna(0)

# Functional features
# Used for EVM-compatible ICOs
functional_feature_cols = [
    "log_write_methods_count",
    "log_read_methods_count",
    "log_suspicious_hit_count",
    "suspicious_method_ratio",
    "normalized_write_read_imbalance",
    "suspicious_severity_score",
    "normalized_suspicious_severity",
    "has_mint",
    "has_blacklist",
    "has_pause",
    "has_tax_change",
    "has_trading_control",
    "has_limit_control",
    "has_exclude_include",
    "has_ownership_control",
    "has_liquidity_control"
]

functional_feature_cols = [col for col in functional_feature_cols if col in df.columns]

# Financial + Functional features
# Used only for EVM records
fc_feature_cols = financial_feature_cols + functional_feature_cols

X_financial_functional_all = df[fc_feature_cols].copy()
X_financial_functional_all = pd.concat([X_financial_functional_all, chain_dummies], axis=1)
X_financial_functional_all = X_financial_functional_all.fillna(0)

# Hybrid cross-chain features
# Used for all records
#
# Important:
# adjusted_functional_risk is excluded from ML input to avoid leakage,
# because it is directly used in the hybrid score formula.
hybrid_extra_cols = [
    "functional_available",
    "is_evm"
]

hybrid_extra_cols = [col for col in hybrid_extra_cols if col in df.columns]

hybrid_feature_cols = financial_feature_cols + functional_feature_cols + hybrid_extra_cols

X_hybrid = df[hybrid_feature_cols].copy()
X_hybrid = pd.concat([X_hybrid, chain_dummies], axis=1)
X_hybrid = X_hybrid.fillna(0)

print("Financial-only feature shape:", X_financial.shape)
print("Financial + Functional feature shape:", X_financial_functional_all.shape)
print("Hybrid feature shape:", X_hybrid.shape)

print("\nHybrid features:")
print(X_hybrid.columns.tolist())

# ============================================================
# Cell 20: Robust ML Training and Evaluation Function
# Handles both 2-class and 3-class labels
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_multiclass_experiment(X, y, experiment_name):
    print("=" * 80)
    print("Experiment:", experiment_name)
    print("=" * 80)

    # Remove missing labels if any
    valid_index = y.dropna().index
    X = X.loc[valid_index].copy()
    y = y.loc[valid_index].copy()

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    n_classes = len(label_encoder.classes_)

    print("Number of classes:", n_classes)
    print("\nClass Mapping:")
    for cls, enc in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)):
        print(f"{cls} = {enc}")

    print("\nLabel Distribution:")
    print(pd.Series(y).value_counts())

    if n_classes < 2:
        raise ValueError(
            f"{experiment_name} has only one class. ML training needs at least 2 classes."
        )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=42,
        stratify=y_encoded
    )

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    # Dynamic XGBoost and CatBoost objective
    if n_classes == 2:
        xgb_model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=4,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_alpha=0.4,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42
        )

        cat_model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=7,
            loss_function="Logloss",
            verbose=False,
            random_seed=42
        )

    else:
        xgb_model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=4,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_alpha=0.4,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=42
        )

        cat_model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=7,
            loss_function="MultiClass",
            verbose=False,
            random_seed=42
        )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.8,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=8,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": xgb_model,

        "CatBoost": cat_model
    }

    results = []
    trained_models = {}

    for model_name, model in models.items():
        print("\n" + "-" * 70)
        print("Training:", model_name)

        if model_name in ["XGBoost", "CatBoost"]:
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)

        trained_models[model_name] = model

        y_pred = model.predict(X_test)
        y_pred = np.array(y_pred).ravel()

        acc = accuracy_score(y_test, y_pred)
        precision_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        try:
            y_proba = model.predict_proba(X_test)

            if n_classes == 2:
                roc_auc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                roc_auc = roc_auc_score(
                    y_test,
                    y_proba,
                    multi_class="ovr",
                    average="weighted"
                )
        except Exception as e:
            roc_auc = np.nan
            print("ROC-AUC error:", e)

        results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Accuracy": acc,
            "Precision": precision_w,
            "Recall": recall_w,
            "F1-score": f1_w,
            "Macro F1": f1_macro,
            "ROC-AUC": roc_auc
        })

        print("Accuracy:", round(acc, 4))
        print("Precision:", round(precision_w, 4))
        print("Recall:", round(recall_w, 4))
        print("F1-score:", round(f1_w, 4))
        print("Macro F1:", round(f1_macro, 4))
        print("ROC-AUC:", round(roc_auc, 4) if pd.notna(roc_auc) else roc_auc)

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        ))

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)

    # Best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print("\nBest Model:", best_model_name)

    # Confusion matrix for best model
    y_pred_best = best_model.predict(X_test)
    y_pred_best = np.array(y_pred_best).ravel()

    cm = confusion_matrix(y_test, y_pred_best)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    plt.figure(figsize=(7, 6))
    disp.plot(values_format="d")
    plt.title(f"{experiment_name} - Confusion Matrix ({best_model_name})")
    plt.tight_layout()
    plt.savefig(
        f"{experiment_name.lower().replace(' ', '_').replace('+', 'plus').replace('-', '_')}_confusion_matrix.png",
        dpi=300
    )
    plt.show()

    # ROC curve for best model
    try:
        y_score = best_model.predict_proba(X_test)

        plt.figure(figsize=(8, 6))

        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
            roc_auc_value = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc_value:.3f}")

        else:
            y_test_bin = label_binarize(
                y_test,
                classes=np.arange(n_classes)
            )

            for i, class_name in enumerate(label_encoder.classes_):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                roc_auc_value = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f"{class_name} AUC = {roc_auc_value:.3f}")

        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{experiment_name} - ROC Curve ({best_model_name})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            f"{experiment_name.lower().replace(' ', '_').replace('+', 'plus').replace('-', '_')}_roc_curve.png",
            dpi=300
        )
        plt.show()

    except Exception as e:
        print("ROC curve could not be generated:", e)

    return results_df, trained_models, best_model_name, label_encoder

# ============================================================
# Cell 21: Experiment A - Financial-only Risk Model
# ============================================================

financial_only_results, financial_only_models, financial_only_best_model, financial_only_encoder = run_multiclass_experiment(
    X=X_financial,
    y=df["financial_only_label"],
    experiment_name="Financial Only"
)

display(financial_only_results)

financial_only_results.to_csv("financial_only_model_results.csv", index=False)
financial_only_results.to_excel("financial_only_model_results.xlsx", index=False)

 # ============================================================
# Cell 22: Experiment B - Financial + Functional Risk Model
# EVM ICOs only
# ============================================================

evm_df = df[df["is_evm"] == 1].copy()

X_financial_functional = X_financial_functional_all.loc[evm_df.index].copy()
y_financial_functional = evm_df["financial_functional_label"]

print("EVM dataset shape:", evm_df.shape)
print("Financial + Functional feature shape:", X_financial_functional.shape)

print("\nFinancial + Functional Label Distribution:")
print(y_financial_functional.value_counts())

financial_functional_results, financial_functional_models, financial_functional_best_model, financial_functional_encoder = run_multiclass_experiment(
    X=X_financial_functional,
    y=y_financial_functional,
    experiment_name="Financial Plus Functional"
)

display(financial_functional_results)

financial_functional_results.to_csv("financial_functional_model_results.csv", index=False)
financial_functional_results.to_excel("financial_functional_model_results.xlsx", index=False)


# ============================================================
# Cell 23: Experiment C - Hybrid Cross-chain Risk Model
# EVM + non-EVM ICOs
# ============================================================

print("Hybrid Label Distribution:")
print(df["hybrid_label"].value_counts())

hybrid_results, hybrid_models, hybrid_best_model, hybrid_encoder = run_multiclass_experiment(
    X=X_hybrid,
    y=df["hybrid_label"],
    experiment_name="Hybrid Cross Chain"
)

display(hybrid_results)

hybrid_results.to_csv("hybrid_cross_chain_model_results.csv", index=False)
hybrid_results.to_excel("hybrid_cross_chain_model_results.xlsx", index=False)


# ============================================================
# Cell 24: Final Comparison of Three Risk Modeling Settings
# ============================================================

all_results = pd.concat([
    financial_only_results,
    financial_functional_results,
    hybrid_results
], ignore_index=True)

# Best model from each experiment
best_experiment_results = (
    all_results
    .sort_values(by=["Experiment", "Accuracy"], ascending=[True, False])
    .groupby("Experiment")
    .head(1)
    .reset_index(drop=True)
)

display(best_experiment_results)

all_results.to_csv("all_model_results_three_experiments.csv", index=False)
all_results.to_excel("all_model_results_three_experiments.xlsx", index=False)

best_experiment_results.to_csv("best_results_three_experiments.csv", index=False)
best_experiment_results.to_excel("best_results_three_experiments.xlsx", index=False)

# ============================================================
# Cell 25: Final Comparison Bar Chart
# ============================================================

metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-score", "Macro F1", "ROC-AUC"]

for metric in metrics_to_plot:
    plt.figure(figsize=(9, 5))
    plt.bar(best_experiment_results["Experiment"], best_experiment_results[metric])
    plt.title(f"Best Model Comparison Across Risk Modeling Settings - {metric}")
    plt.xlabel("Risk Modeling Setting")
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(f"best_experiment_comparison_{metric.lower().replace('-', '_').replace(' ', '_')}.png", dpi=300)
    plt.show()


# ============================================================
# Cell 26: Select Overall Best Experiment and Model
# ============================================================

overall_best = all_results.sort_values(by="Accuracy", ascending=False).iloc[0]

print("Overall Best Result:")
print(overall_best)

best_experiment_name = overall_best["Experiment"]
best_model_name = overall_best["Model"]

print("\nBest Experiment:", best_experiment_name)
print("Best Model:", best_model_name)

# ============================================================
# Cell 27: Feature Importance - Best Hybrid Model
# ============================================================

best_hybrid_model_name = hybrid_results.iloc[0]["Model"]
best_hybrid_model = hybrid_models[best_hybrid_model_name]

print("Best Hybrid Model:", best_hybrid_model_name)

# Get feature importance
if hasattr(best_hybrid_model, "feature_importances_"):
    importances = best_hybrid_model.feature_importances_

elif best_hybrid_model_name == "Logistic Regression":
    lr_model = best_hybrid_model.named_steps["model"]
    importances = np.abs(lr_model.coef_).mean(axis=0)

else:
    raise ValueError("Feature importance is not available for this model.")

feature_importance_df = pd.DataFrame({
    "Feature": X_hybrid.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

display(feature_importance_df.head(20))

feature_importance_df.to_csv("hybrid_feature_importance.csv", index=False)
feature_importance_df.to_excel("hybrid_feature_importance.xlsx", index=False)
 
# Plot top 15 feature importance 
plt.figure(figsize=(9, 7))

top_features = feature_importance_df.head(15).sort_values(by="Importance", ascending=True)

plt.barh(top_features["Feature"], top_features["Importance"])
plt.title(f"Top 15 Feature Importance - Hybrid Cross-chain ({best_hybrid_model_name})")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("hybrid_top_15_feature_importance.png", dpi=300)
plt.show()

