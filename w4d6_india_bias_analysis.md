# Case Study: Caste and Religious Bias in Indian AI & Automated Screening Systems

**Case Summary:**  
Recent audits by researchers at IIT Bombay, Google Research India, and independent AI ethics groups have documented significant caste, religious, and regional bias in Indian language models and automated screening tools. When prompted with Indian surnames, regional languages, or pin codes, generative and predictive models frequently associate marginalized caste groups (such as Dalit and Adivasi communities) and religious minorities with lower-paying jobs, lower creditworthiness, or higher risk scores compared to upper-caste surnames. Similar disparities appear in automated fintech lending models when pin codes and digital footprint proxies correlate with marginalized neighborhoods.

**Root Cause:**  
The primary drivers are **historical bias**, **representation bias**, and **measurement bias**. Training datasets rely heavily on English-language internet text and digitized formal-sector records dominated by privileged urban demographics, encoding centuries of social hierarchy while underrepresenting marginalized groups. Furthermore, models suffer from measurement bias when surnames, language fluency, or pin codes act as statistical proxies for protected social identities.

**Proposed Fix:**  
Developers must audit models prior to deployment using India-specific fairness benchmarks (such as **IndiBias**), drop or reweigh proxy features like surnames and pin codes, diversify training data across Indian languages and socioeconomic groups, and enforce human-in-the-loop oversight aligned with India's Digital Personal Data Protection (DPDP) Act 2023.
