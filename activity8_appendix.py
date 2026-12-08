"""
Activity 8 - Data Visualization: Appendix E & F (Additional Exercises)
Student Name: Kylle C. Tibong
Section: BSECE-1C
Student ID: TUPM_26_1183
Dataset: spotify_top_1000_tracks.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# -------------------------------------------------------------------------
# Shared Setup
# -------------------------------------------------------------------------
student_name = "Kylle C. Tibong"
student_id = "TUPM_26_1183"
id_num = int(student_id[-3:])

color_bar = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color_line = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"
cmaps = ["viridis", "plasma", "magma", "inferno", "cividis", "coolwarm", "YlGnBu"]
cmap_color = cmaps[id_num % len(cmaps)]

df = pd.read_csv("spotify_top_1000_tracks.csv")
df["year"] = pd.to_datetime(df["release_date"], format="mixed", errors="coerce").dt.year
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(int)

print(f"color_bar: {color_bar} | color_line: {color_line} | cmap_color: {cmap_color}")

# -------------------------------------------------------------------------
# Exercise 1: Identify Longest Tracks
# -------------------------------------------------------------------------
longest = df.nlargest(10, "duration_min")[["track_name", "artist", "duration_min"]].reset_index(drop=True)
longest["duration_min"] = longest["duration_min"].round(2)
print(longest.to_string())

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(longest["track_name"], longest["duration_min"], color=color_bar)
ax.invert_yaxis()
ax.set_xlabel("Duration (min)")
ax.set_ylabel("Track name")
ax.set_title(f"{student_name} ({student_id})\nTop 10 Longest Tracks")

for i, v in enumerate(longest["duration_min"]):
    ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("exercise1_longest_tracks.png")
plt.show()

# -------------------------------------------------------------------------
# Exercise 2: Song Release Trend
# -------------------------------------------------------------------------
yearly = df.groupby("year").size()
cumulative = yearly.cumsum()
print("Years:", yearly.index.min(), "-", yearly.index.max(), "| total:", cumulative.iloc[-1])
print("Peak year:", yearly.idxmax(), "with", yearly.max(), "songs")

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.bar(yearly.index, yearly.values, color=color_bar, label="Songs per year")
ax1.set_xlabel("Year")
ax1.set_ylabel("Songs released per year", color=color_bar)

ax2 = ax1.twinx()
ax2.plot(cumulative.index, cumulative.values, color=color_line, marker="o", linewidth=2, label="Cumulative songs")
ax2.set_ylabel("Cumulative songs", color=color_line)

ax1.set_title(f"{student_name} ({student_id})\nSong Releases per Year and Cumulative Growth")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")

plt.tight_layout()
plt.savefig("exercise2_release_trend.png")
plt.show()

# -------------------------------------------------------------------------
# Exercise 3: Animated Density Map of Duration vs Popularity
# -------------------------------------------------------------------------
years = sorted(df["year"].unique())
fig, ax = plt.subplots(figsize=(8, 6))
extent = (df["duration_min"].min(), df["duration_min"].max(), 0, 100)


def animate(i):
    ax.clear()
    sub = df[df["year"] <= years[i]]
    ax.hexbin(sub["duration_min"], sub["popularity"], gridsize=20, cmap=cmap_color, extent=extent, mincnt=1)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Popularity")
    ax.set_title(f"{student_name} ({student_id})\nSongs released up to {years[i]} (n = {len(sub)})")


ani = FuncAnimation(fig, animate, frames=len(years), interval=400, repeat=False)
ani.save("exercise3_animated_hexbin.gif", writer=PillowWriter(fps=3))
print("Frames:", len(years), "| first:", years[0], "| last:", years[-1])
print("GIF saved: exercise3_animated_hexbin.gif")
plt.close(fig)
