import sqlite3
from datetime import date, timedelta

DB_path = "levelup.db"


def get_connection():
    return sqlite3.connect(DB_path)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
     CREATE TABLE IF NOT EXISTS workouts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workout_date TEXT NOT NULL,
        exercise TEXT NOT NULL,
        sets INTEGER NOT NULL,
        reps INTEGER NOT NULL,
        weight_kg REAL NOT NULL,
        sleep_hours REAL NOT NULL,
        soreness INTEGER NOT NULL,
        notes TEXT
     )
""")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS player_stats (
            id INTEGER PRIMARY KEY,
            level INTEGER NOT NULL,
            xp INTEGER NOT NULL,
            streak_days INTEGER NOT NULL
        )
    """)



    cursor.execute("""
        INSERT OR IGNORE INTO player_stats (id, level, xp, streak_days)
        VALUES (1, 1, 0, 0)
    """)

    conn.commit()
    conn.close()


def compute_live_streak(cursor) -> int:
    """Calculates active consecutive workout days ending today or yesterday."""
    cursor.execute("SELECT DISTINCT workout_date FROM workouts ORDER BY workout_date DESC")
    dates = [row[0] for row in cursor.fetchall()]

    if not dates:
        return 0

    today = date.today()
    yesterday = today - timedelta(days=1)

    if dates[0] == today.isoformat():
        check_day = today
    elif dates[0] == yesterday.isoformat():
        check_day = yesterday
    else:
        return 0

    streak = 0
    for d in dates:
        if d == check_day.isoformat():
            streak += 1
            check_day -= timedelta(days=1)
        else:
            break
    return streak


def log_workout(exercise, sets, reps, weight_kg, sleep_hours, soreness, notes=""):
    conn = get_connection()
    cursor = conn.cursor()

    today = date.today().isoformat()

    # 1. Save today's workout
    cursor.execute("""
        INSERT INTO workouts (workout_date, exercise, sets, reps, weight_kg, sleep_hours, soreness, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (today, exercise, sets, reps, weight_kg, sleep_hours, soreness, notes))

    # 2. Update XP and Level
    cursor.execute("SELECT xp FROM player_stats WHERE id = 1")
    current_xp = cursor.fetchone()[0]
    new_xp = current_xp + 25
    new_level = (new_xp // 100) + 1

    new_streak = compute_live_streak(cursor)

    # 4. Save updated RPG stats
    cursor.execute("""
        UPDATE player_stats
        SET level = ?, xp = ?, streak_days = ?
        WHERE id = 1
    """, (new_level, new_xp, new_streak))

    conn.commit()
    conn.close()


def get_player_stats():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT level, xp FROM player_stats WHERE id = 1")
    level, xp = cursor.fetchone()
    live_streak = compute_live_streak(cursor)
    conn.close()
    return (level, xp, live_streak)

def get_recent_workouts(limit = 5):
      conn = get_connection()
      cursor = conn.cursor()
      cursor.execute("""
      SELECT id, workout_date, exercise, sets, reps, weight_kg, sleep_hours,  soreness, notes
      FROM workouts
      ORDER BY id DESC
      LIMIT ?
      """, (limit,))
      rows = cursor.fetchall()
      conn.close()
      return rows


if __name__ == "__main__":
    init_db()
   # log_workout("bench_press", 3, 8, 60.0, 7.5, 4, "felt strong")
    print("Player Stats:", get_player_stats())
    print("Recent Workouts:", get_recent_workouts())





