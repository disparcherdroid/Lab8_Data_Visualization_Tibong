"""
Activity 8 - Data Visualization: Lab Snippets (0 to 20)
Student Name: Kylle C. Tibong
Section: BSECE-1C
Student ID: TUPM_26_1183
Dataset: spotify_top_1000_tracks.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure output directory exists for saved plots
os.makedirs("outputs_lab", exist_ok=True)

# -------------------------------------------------------------------------
# Snippet 0: Student Setup & Color Generation
# -------------------------------------------------------------------------
student_name = "Kylle C. Tibong"
student_id = "TUPM_26_1183"
id_num = int(student_id[-3:])

color1 = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color2 = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"

print(f"Student: {student_name} | ID: {student_id} | id_num: {id_num}")
print(f"color1: {color1} | color2: {color2}")

# Load dataset
df = pd.read_csv("spotify_top_1000_tracks.csv")

# Note: tempo column is absent in this CSV; skip tempo_category if not present
if "tempo" not in df.columns:
    print("Warning: 'tempo' column not found in dataset. Skipping tempo_category step.")

# Parse release_date with format='mixed' (fixes year-only strings like '2002')
df["release_date_parsed"] = pd.to_datetime(df["release_date"], format="mixed", errors="coerce")
df["release_year"] = df["release_date_parsed"].dt.year
df["decade"] = (df["release_year"] // 10) * 10

# Identify top 3 artists overall for multi-snippet comparisons
top3_artists = df["artist"].value_counts().head(3).index.tolist()

# -------------------------------------------------------------------------
# Snippet 1: Histogram of duration_min (30 bins, color1)
# -------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["duration_min"], bins=30, color=color1, edgecolor="black", alpha=0.85)
plt.title(f"{student_name} ({student_id}) - Distribution of Song Durations")
plt.xlabel("Duration (min)")
plt.ylabel("Frequency")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_01.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 2: Boxplot of popularity by decade (palette='coolwarm')
# -------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(x="decade", y="popularity", hue="decade", data=df, palette="coolwarm", legend=False)
plt.title(f"{student_name} ({student_id}) - Popularity by Decade")
plt.xlabel("Decade")
plt.ylabel("Popularity")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_02.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 3: Countplot of the top 10 artists (horizontal)
# -------------------------------------------------------------------------
top10_artists = df["artist"].value_counts().head(10).index
plt.figure(figsize=(9, 5))
sns.countplot(
    y="artist",
    hue="artist",
    data=df[df["artist"].isin(top10_artists)],
    order=top10_artists,
    palette="viridis",
    legend=False,
)
plt.title(f"{student_name} ({student_id}) - Top 10 Artists by Track Count")
plt.xlabel("Count")
plt.ylabel("Artist")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_03.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 4: Violin plot of duration by decade
# -------------------------------------------------------------------------
plt.figure(figsize=(9, 5))
sns.violinplot(
    x="decade",
    y="duration_min",
    hue="decade",
    data=df,
    density_norm="width",
    palette="coolwarm",
    legend=False,
)
plt.title(f"{student_name} ({student_id}) - Song Duration Distribution by Decade")
plt.xlabel("Decade")
plt.ylabel("Duration (min)")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_04.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 5: Line graph of average popularity per decade
# -------------------------------------------------------------------------
avg_pop_decade = df.groupby("decade")["popularity"].mean()
plt.figure(figsize=(8, 5))
plt.plot(avg_pop_decade.index, avg_pop_decade.values, color=color1, marker="o", linewidth=2)
plt.title(f"{student_name} ({student_id}) - Average Popularity per Decade")
plt.xlabel("Decade")
plt.ylabel("Average Popularity")
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_05.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 6: Area plot of songs per release year
# -------------------------------------------------------------------------
songs_per_year = df.groupby("release_year").size()
plt.figure(figsize=(9, 5))
plt.fill_between(songs_per_year.index, songs_per_year.values, color=color2, alpha=0.6)
plt.plot(songs_per_year.index, songs_per_year.values, color=color1, linewidth=1.5)
plt.title(f"{student_name} ({student_id}) - Songs Released per Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Songs")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_06.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 7: FacetGrid of duration vs popularity per decade
# -------------------------------------------------------------------------
g = sns.FacetGrid(df, col="decade", col_wrap=4, height=3.2)
g.map_dataframe(sns.scatterplot, x="duration_min", y="popularity", color=color1, alpha=0.6)
g.set_axis_labels("Duration (min)", "Popularity")
g.fig.suptitle(f"{student_name} ({student_id}) - Duration vs Popularity by Decade", y=1.02)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_07.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 8: Stem plot of the 10 longest songs
# -------------------------------------------------------------------------
longest10 = df.nlargest(10, "duration_min")
plt.figure(figsize=(10, 6))
plt.stem(longest10["track_name"], longest10["duration_min"])
plt.xticks(rotation=90)
plt.title(f"{student_name} ({student_id}) - Top 10 Longest Songs")
plt.xlabel("Track Name")
plt.ylabel("Duration (min)")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_08.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 9: Dot chart of the top 5 artists by average duration
# -------------------------------------------------------------------------
top5_avg_dur = df.groupby("artist")["duration_min"].mean().nlargest(5)
plt.figure(figsize=(8, 5))
plt.plot(top5_avg_dur.values, top5_avg_dur.index, "o", color=color1, markersize=9)
plt.title(f"{student_name} ({student_id}) - Top 5 Artists by Average Duration")
plt.xlabel("Average Duration (min)")
plt.ylabel("Artist")
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_09.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 10: Stacked bar of the top 3 artists by decade
# -------------------------------------------------------------------------
df_top3 = df[df["artist"].isin(top3_artists)]
stacked_counts = df_top3.groupby(["decade", "artist"]).size().unstack(fill_value=0)
stacked_counts.plot(kind="bar", stacked=True, figsize=(8, 5), color=[color1, color2, "#2ca02c"])
plt.title(f"{student_name} ({student_id}) - Top 3 Artists Song Count by Decade")
plt.xlabel("Decade")
plt.ylabel("Song Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_10.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 11: Horizontal bars of the top 10 tracks by popularity
# -------------------------------------------------------------------------
top10_pop = df.nlargest(10, "popularity").iloc[::-1]
plt.figure(figsize=(9, 5))
plt.barh(top10_pop["track_name"], top10_pop["popularity"], color=color1)
plt.title(f"{student_name} ({student_id}) - Top 10 Tracks by Popularity")
plt.xlabel("Popularity")
plt.ylabel("Track Name")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_11.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 12: Strip plot of duration for the top 3 artists
# -------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.stripplot(
    x="artist",
    y="duration_min",
    hue="artist",
    data=df_top3,
    palette=[color1, color2, "#2ca02c"],
    jitter=True,
    size=7,
    legend=False,
)
plt.title(f"{student_name} ({student_id}) - Duration Spread for Top 3 Artists")
plt.xlabel("Artist")
plt.ylabel("Duration (min)")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_12.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 13: Pie chart of the top 5 albums
# -------------------------------------------------------------------------
top5_albums = df["album"].value_counts().head(5)
plt.figure(figsize=(7, 7))
plt.pie(top5_albums.values, labels=top5_albums.index, autopct="%1.1f%%", startangle=140)
plt.title(f"{student_name} ({student_id}) - Share Among Top 5 Albums")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_13.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 14: Clustermap of the correlation between popularity and duration
# -------------------------------------------------------------------------
corr_2x2 = df[["popularity", "duration_min"]].corr()
cg = sns.clustermap(corr_2x2, annot=True, cmap="coolwarm", figsize=(5, 5))
cg.fig.suptitle(f"{student_name} ({student_id}) - Popularity & Duration Correlation", y=1.02)
plt.savefig("outputs_lab/snippet_14.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 15: Pair plot of duration, popularity, and release year
# -------------------------------------------------------------------------
pp = sns.pairplot(df[["duration_min", "popularity", "release_year"]], diag_kind="kde")
pp.fig.suptitle(f"{student_name} ({student_id}) - Pairwise Relationships", y=1.02)
plt.savefig("outputs_lab/snippet_15.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 16: Bar plot of songs released per year
# -------------------------------------------------------------------------
plt.figure(figsize=(12, 5))
plt.bar(songs_per_year.index.astype(str), songs_per_year.values, color=color1)
plt.xticks(rotation=90)
plt.title(f"{student_name} ({student_id}) - Bar Plot of Songs Released per Year")
plt.xlabel("Release Year")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_16.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 17: Swarm plot of popularity per artist (first 50 rows)
# -------------------------------------------------------------------------
df_first50 = df.head(50)
plt.figure(figsize=(12, 5))
sns.swarmplot(
    x="artist",
    y="popularity",
    hue="artist",
    data=df_first50,
    palette="tab20",
    legend=False,
)
plt.xticks(rotation=90)
plt.title(f"{student_name} ({student_id}) - Popularity per Artist (First 50 Rows)")
plt.xlabel("Artist")
plt.ylabel("Popularity")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_17.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 18: Hexbin of duration vs popularity
# -------------------------------------------------------------------------
plt.figure(figsize=(8, 6))
hb = plt.hexbin(df["duration_min"], df["popularity"], gridsize=20, cmap="coolwarm", mincnt=1)
plt.colorbar(hb, label="Count")
plt.title(f"{student_name} ({student_id}) - Duration vs Popularity Density")
plt.xlabel("Duration (min)")
plt.ylabel("Popularity")
plt.tight_layout()
plt.savefig("outputs_lab/snippet_18.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 19: ECDF of duration
# -------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.ecdfplot(data=df, x="duration_min", color=color1, linewidth=2)
plt.title(f"{student_name} ({student_id}) - ECDF of Song Durations")
plt.xlabel("Duration (min)")
plt.ylabel("Proportion")
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_19.png")
plt.close()

# -------------------------------------------------------------------------
# Snippet 20: Grouped bar of average popularity by decade for the top 3 artists
# -------------------------------------------------------------------------
grouped_pop = df_top3.groupby(["decade", "artist"])["popularity"].mean().unstack(fill_value=0)
grouped_pop.plot(kind="bar", figsize=(8, 5), color=[color1, color2, "#2ca02c"])
plt.title(f"{student_name} ({student_id}) - Avg Popularity by Decade (Top 3 Artists)")
plt.xlabel("Decade")
plt.ylabel("Average Popularity")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs_lab/snippet_20.png")
plt.close()

print("All 20 lab snippets executed and saved to outputs_lab/.")
