# 全球航空运量增长：机场旅客量与起降架次（2010 → 2025）

日期：2026-11-04
问题：论文引言第一段"2010–2025 年民航运量增长"用哪份来源、哪些数字？

## 文件

| 文件 | 来源 | 位置 |
|---|---|---|
| `papers/ACI_LAC_Global_Outlook_2010_ICAO_NGAP_Quito_2011.pdf` | ACI Latin America & the Caribbean（Javier Martinez Botacio）在 ICAO NGAP/TRAINAIR PLUS Regional Conference Americas 的报告，Quito，2011-11-14，存于 icao.int | 幻灯片 7（PDF 第 4 页）"Global Outlook: 2010" |
| `papers/ACI_World_Busiest_Airports_Final_2025_Release_2026-07-15.html` | ACI World 新闻稿 "World's Busiest Airports: Atlanta Holds, Asia Climbs…"，2026-07-15，2025 年终值（final 2025 data），覆盖 2,817 个机场 | 正文 |
| `papers/IATA_Chart_of_the_Week_US_ATC_Delays_2026-08-21.pdf` | IATA Sustainability & Economics, Chart of the Week "US ATC-Caused Delays Outpaced Traffic Growth"，2026-08-21；数据来自 IATA、OAG、FAA，仅美国定期客运航班 | 1 页 |
| `papers/FAA_EUROCONTROL_US_Europe_Comparison_2017.pdf` | FAA ATO 与 EUROCONTROL《2017 Comparison of ATM-Related Operational Performance: U.S./Europe》，2019-03 | 摘要 PDF 第 13 页；§5.3.4 PDF 第 82 页 |

## 我核对过的数字

两份都是 ACI 的机场口径（一架次起飞或降落各算一次 movement；旅客在出发和到达机场各计一次），口径一致，可以直接比较。

| 指标 | 2010 | 2025 | 变化 |
|---|---|---|---|
| 全球机场旅客量 | 5.04 billion（+6.6%） | 9.8 billion（+3.7%） | 约 ×1.9 |
| 全球飞机起降架次 | 74 million（+1.1%） | 103.1 million（+2.0%） | 约 +39% |

## 运行效率（美国）

IATA（2015 → 2025，美国定期客运航班）：

| 年份 | 航班数（百万） | 非天气 ATC 延误（百万分钟） |
|---|---|---|
| 2015 | 8.9 | 2.9 |
| 2019 | 9.6 | 3.6 |
| 2025 | 9.4 | 7.1 |

- 原文："The number of scheduled passenger flights in the US increased by only 4.9% over the 2015-2025 period, while the non-weather ATC delays they incurred surged by 143%."
- 原文："IATA estimates that FAA-related delays generated approximately USD 10.9 billion in costs for airlines and passengers between 2015 and 2025."
- 原文：延误高度集中，"Just ten FAA facilities cause nearly two-thirds of the total."

FAA/EUROCONTROL（2017 年数据）：进近最后 100 NM 内（ASMA，到达前 40/100 NM 环）的额外飞行时间，美国主要 34 个机场平均 2.5 min/架次，欧洲 2.8 min；伦敦希思罗 9.5 min。原文："average additional ASMA time was 2.5 minutes per arrival in the U.S. in 2017"。

## 没有采用的数字

- ICAO/World Bank（WDI `IS.AIR.PSGR`、`IS.AIR.DPRT`，承运人口径）：2010 年 2.67 billion 旅客、30.2 million 架次离港；序列只到 2023 年，且与机场口径不同，不与 ACI 混用。
- ICAO Annual Report 2024：2024 年定期航班 4.7 billion 旅客、37.4 million 离港（承运人口径）。
- FAA/NEXTOR 2019 年延误成本 330 亿美元：faa.gov 上找不到原始 PDF，只有 Airlines for America 的二手转述，未采用。
- "中大型机场平均起降架次"：ACI 两年覆盖的机场数不同（2025 年 2,817 个），按机场平均不可比，未采用。
