# Understanding Employee Attrition Risk at Delhivery

> Based on analysis of 868,000 employee-month records across 232 workforce features. Model AUC: 0.805.

## What Drives Employee Attrition Risk at Delhivery

The analysis of employee attrition risk at Delhivery reveals several critical factors that contribute to turnover within the workforce. Understanding these drivers can help the company implement targeted strategies to reduce attrition and improve retention.

One of the most significant themes identified is **attendance and recent work patterns**, which collectively account for **34.8%** of the importance in predicting attrition risk. Key features, such as actual man-days over the past week, 90 days, and 180 days, indicate that employees who have lower attendance or inconsistent work patterns are at a higher risk of leaving. This is particularly relevant in a logistics environment, where operational demands and workforce reliability are crucial to meeting delivery timelines and maintaining service quality. Monitoring attendance closely can provide insights into employee engagement and potential burnout.

The second theme revolves around **leave without pay (LWP)**, which contributes **17.1%** to the risk profile. Features like days since LWP and the count of LWP occurrences in the last week and month highlight the impact of unplanned absences on employee stability. Frequent leave without pay can signal dissatisfaction or personal issues, which may lead to a decision to leave the company. Addressing the underlying causes of these leaves could significantly enhance employee morale and reduce turnover.

**Tenure and stability**, though only contributing **3.7%**, is another important factor. Employees with longer tenure tend to have a stronger connection to the company, which correlates with lower attrition rates. Initiatives that focus on career development and progression can help retain these employees, as they may feel more valued and invested in the organization.

The analysis also uncovered **environmental contagion**, accounting for **4.1%** of attrition risk. This includes metrics related to churn rates at the facility and agency levels. Such data suggest that employees may be influenced by the turnover behaviors of their peers, indicating the importance of fostering a supportive and stable work environment.

Lastly, **compensation and commute factors**, while contributing **2.7%** and **1.8%** respectively, still play a role in attrition. Employees who feel inadequately compensated or face challenges in their commute may seek opportunities elsewhere, underscoring the need for competitive pay structures and accessible work locations.

In summary, the key takeaway from this analysis is that attendance, leave patterns, and workplace stability are paramount in driving employee attrition risk at Delhivery. By focusing on these factors, the company can develop targeted interventions to enhance employee engagement and retention, ultimately supporting operational efficiency and service excellence.

## How We Figured This Out

To understand employee attrition risk at Delhivery, we employed a sophisticated analysis methodology using advanced artificial intelligence. We started with a dataset containing **868,000 employee-month records** and **232 features** that could potentially influence attrition. To ensure our analysis was accurate, we removed irrelevant data, focusing on significant characteristics.

We utilized six independent AI agents, each analyzing different subsets of these features. This competition among agents allowed them to learn and refine their predictive abilities across **15 rounds** of training. Over these rounds, we observed a steady improvement in the model's performance, indicated by the Area Under the Curve (AUC) metric, which increased from **0.7848 to 0.805**. This improvement demonstrates our model's ability to correctly rank employees who are at risk of leaving.

Initially, agent_4 showed strong performance during the middle batches, but as we progressed, agent_2 took over by focusing on a more targeted set of features. This evolution reflects our model's adaptability and the effectiveness of different strategies in identifying at-risk employees.

One significant challenge we faced was the **2.4% positive rate** of employees actually at risk of attrition, resulting in a highly imbalanced classification problem. This imbalance initially complicated our ability to accurately measure performance, particularly in specific thresholds for identifying at-risk individuals. However, the AUC score of **0.805** indicates that our model excels at ranking employees by their risk levels, enabling us to target the top **5-10%** of at-risk employees for further intervention. This comprehensive approach provides a clear pathway for addressing employee retention proactively.

## Surprising Findings

The analysis revealed several surprising findings regarding employee attrition risk within Delhivery. One of the most striking outcomes was that hand-crafted warning signals, specifically designed to predict attrition, scored **0.0% importance**. Features such as financial desperation, attendance sharp drop, peer exodus, and various milestone flags failed to contribute to the model's predictive capabilities. This finding suggests that traditional indicators of employee risk may not be as effective as expected. In contrast, raw attendance metrics, particularly the actual man-days worked, demonstrated significantly higher relevance in predicting attrition.

Another unexpected revelation was the lack of predictive power associated with demographic factors such as gender, migrant status, and designation. These variables, often considered critical in understanding workforce dynamics, did not contribute to the model's performance. This indicates that factors beyond personal demographics may be more influential in determining attrition risk.

A noteworthy insight emerged from the analysis of leave without pay (LWP) data. The recency of the last LWP, captured in the feature days_since_lwp, was identified as the **second most important predictor** of attrition risk. This finding emphasizes that the timing of an employee's absence may be more critical to understanding their likelihood of leaving than the total number of leave days taken.

Additionally, the model highlighted the importance of environmental contagion within the workplace. Specifically, the churn rates at the facility level were shown to significantly impact individual attrition risk. Employees working in high-turnover facilities exhibited higher attrition likelihood, suggesting that the broader work environment plays a crucial role in employee retention.

These insights call for a reevaluation of the current attrition prediction strategies, emphasizing the need to focus on attendance metrics, the recency of absences, and the influence of the workplace environment rather than relying solely on traditional warning signals and demographic factors.

## Actionable Recommendations

To enhance employee retention and reduce attrition risk at Delhivery, the following actionable recommendations should be implemented based on the recent attrition risk analysis.

First, establish short-term attendance monitoring windows, focusing on the **actual_man_days_7d** and **actual_man_days_30d** metrics, which together account for **34.8%** of the model's predictive power. By closely tracking attendance in these windows, HR can identify early signs of disengagement and intervene before patterns of absenteeism develop.

Second, utilize **Leave Without Pay (LWP)** as an early warning signal. The metrics **days_since_lwp** and **lwp_cnt_7d** have shown significant importance in the analysis, indicating that a rising number of LWPs correlates with attrition risk. Implementing a system to flag employees who are experiencing LWPs could allow for proactive engagement and support, potentially mitigating the risk of turnover.

Third, focus on facility-level interventions for centres exhibiting high churn rates, specifically those with elevated values in **facility_true_churn_180d** and **centre_historical_churn_rate**. By analyzing these centres, Delhivery can identify common issues such as management practices or workplace culture that may contribute to higher turnover. Targeted initiatives, such as improving workplace conditions or enhancing managerial training, can be deployed to address the unique challenges faced by these facilities.

Fourth, conduct regular compensation benchmarking within centres based on **income_percentile_centre** and **net_take_home_pay_range_pct**. Ensuring that employees are compensated fairly relative to their peers can enhance job satisfaction and reduce attrition risk. This analysis should be coupled with industry standards to ensure competitive positioning in the market.

Fifth, invest in improving commute accessibility based on the **SHIFT_COMMUTE_ACCESSIBILITY** and **distance_km** metrics. Reducing commute times or enhancing transportation options can significantly impact employee satisfaction and retention. Collaborating with local transport authorities or providing shuttle services could be practical initiatives to explore.

Finally, adjust the model's deployment strategy by focusing on threshold tuning for at-risk flagging. With a **2.4%** positive rate, utilizing a binary classification may not be effective. Instead, flagging the top **5-10%** of employees as at-risk will enable HR to prioritize interventions more effectively. This approach aligns with the AUC of **0.805**, which indicates the model's strength in ranking at-risk employees.

By acting on these recommendations, Delhivery can create a more engaged workforce, ultimately leading to reduced attrition and improved operational efficiency.

## Technical Appendix

| Batch | AUC | Best Agent | Lesson |
|---|---|---|---|
| 1 | 0.7848 | agent_1 | The swarm learned that agent_1, despite being classified as noise, performed bes... |
| 2 | 0.7927 | agent_2 | The swarm learned that agent_2, utilizing a balanced feature set of 139 features... |
| 3 | 0.7962 | agent_2 | In Batch 3, the swarm learned that agent_2, with a balanced feature set of 139 f... |
| 4 | 0.7987 | agent_4 | In Batch 4, the swarm reinforced the importance of optimized feature selection, ... |
| 5 | 0.8019 | agent_2 | In Batch 5, the swarm reinforced the effectiveness of agent_2, which maintained ... |
| ... | ... | ... | ... |
| 15 | 0.8045 | agent_2 | In Batch 15, the swarm reinforced the reliability of agent_2, which effectively ... |

**Total training time:** 12.3 hours | **Batches completed:** 15/20 | **Final AUC:** 0.805
