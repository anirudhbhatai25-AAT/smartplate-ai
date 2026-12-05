import hashlib
import os
import random
import sqlite3
from datetime import datetime, timedelta

try:
    import mysql.connector
    HAS_MYSQL_DRIVER = True
except Exception:
    HAS_MYSQL_DRIVER = False

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "smartplate_db",
}
SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smartplate.db")

_BACKEND_MODE = None  # "mysql" or "sqlite"


def set_sqlite_override(path):
    """Allows tests to point db.py at an isolated temporary SQLite database."""
    global SQLITE_PATH, _BACKEND_MODE
    SQLITE_PATH = path
    _BACKEND_MODE = "sqlite"


def _detect_backend():
    global _BACKEND_MODE
    if _BACKEND_MODE is not None:
        return _BACKEND_MODE
    if HAS_MYSQL_DRIVER:
        try:
            cfg = dict(DB_CONFIG)
            cfg.pop("database", None)
            conn = mysql.connector.connect(**cfg, connection_timeout=2)
            conn.close()
            _BACKEND_MODE = "mysql"
            return _BACKEND_MODE
        except Exception:
            pass
    _BACKEND_MODE = "sqlite"
    return _BACKEND_MODE


def get_connection(use_db=True):
    mode = _detect_backend()
    if mode == "mysql":
        cfg = dict(DB_CONFIG)
        if not use_db:
            cfg.pop("database", None)
        return mysql.connector.connect(**cfg)
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    mode = _detect_backend()
    if mode == "mysql":
        conn = get_connection(use_db=False)
        cur = conn.cursor()
        cur.execute("CREATE DATABASE IF NOT EXISTS smartplate_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        conn.commit()
        cur.close()
        conn.close()

        conn = get_connection(use_db=True)
        cur = conn.cursor()

        cur.execute("SHOW TABLES LIKE 'canteen_logs'")
        if cur.fetchone():
            cur.execute("SHOW COLUMNS FROM canteen_logs LIKE 'service_date'")
            if not cur.fetchone():
                cur.execute("DROP TABLE IF EXISTS closing_logs")
                cur.execute("DROP TABLE IF EXISTS forecasts")
                cur.execute("DROP TABLE IF EXISTS model_registry")
                cur.execute("DROP TABLE IF EXISTS canteen_logs")
                conn.commit()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS canteen_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                service_date DATE NOT NULL,
                day_name VARCHAR(10) NOT NULL,
                day_of_week INT NOT NULL,
                is_weekend TINYINT NOT NULL,
                expected_attendance INT NOT NULL,
                weather VARCHAR(20) NOT NULL,
                campus_event VARCHAR(40) NOT NULL,
                menu_type VARCHAR(60) NOT NULL,
                actual_meals INT NOT NULL,
                traditional_prep INT NOT NULL,
                replenished_meals INT NOT NULL DEFAULT 0,
                waste_meals INT NOT NULL,
                waste_kg DECIMAL(6,2) NOT NULL,
                data_source VARCHAR(30) NOT NULL DEFAULT 'SIMULATED',
                recorded_by VARCHAR(60) NOT NULL DEFAULT 'System',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_service_slot (service_date, menu_type)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_id VARCHAR(32) PRIMARY KEY,
                service_date DATE NOT NULL,
                day_name VARCHAR(10) NOT NULL,
                menu_type VARCHAR(60) NOT NULL,
                expected_attendance INT NOT NULL,
                weather VARCHAR(20) NOT NULL,
                campus_event VARCHAR(40) NOT NULL,
                q10_meals INT NOT NULL,
                q25_meals INT NOT NULL,
                q50_meals INT NOT NULL,
                q75_meals INT NOT NULL,
                q90_meals INT NOT NULL,
                recommended_prep INT NOT NULL,
                critical_fractile DECIMAL(5,3) NOT NULL,
                model_version VARCHAR(60) NOT NULL,
                issued_by VARCHAR(60) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS closing_logs (
                closing_id INT AUTO_INCREMENT PRIMARY KEY,
                forecast_id VARCHAR(32) NULL,
                service_date DATE NOT NULL,
                menu_type VARCHAR(60) NOT NULL,
                initial_prepared INT NOT NULL,
                replenished_meals INT NOT NULL DEFAULT 0,
                actual_consumed INT NOT NULL,
                actual_waste INT NOT NULL,
                forecast_error INT NULL,
                recorded_by VARCHAR(60) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_closing_slot (service_date, menu_type)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_registry (
                version_id VARCHAR(40) PRIMARY KEY,
                algorithm VARCHAR(40) NOT NULL,
                train_rows INT NOT NULL,
                real_rows INT NOT NULL,
                val_mae DECIMAL(6,2) NOT NULL,
                status VARCHAR(25) NOT NULL,
                notes VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM canteen_logs")
        count = cur.fetchone()[0]
        cur.close()
        conn.close()
    else:
        conn = get_connection()
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS canteen_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                service_date TEXT NOT NULL,
                day_name TEXT NOT NULL,
                day_of_week INTEGER NOT NULL,
                is_weekend INTEGER NOT NULL,
                expected_attendance INTEGER NOT NULL,
                weather TEXT NOT NULL,
                campus_event TEXT NOT NULL,
                menu_type TEXT NOT NULL,
                actual_meals INTEGER NOT NULL,
                traditional_prep INTEGER NOT NULL,
                replenished_meals INTEGER NOT NULL DEFAULT 0,
                waste_meals INTEGER NOT NULL,
                waste_kg REAL NOT NULL,
                data_source TEXT NOT NULL DEFAULT 'SIMULATED',
                recorded_by TEXT NOT NULL DEFAULT 'System',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (service_date, menu_type)
            );
            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_id TEXT PRIMARY KEY,
                service_date TEXT NOT NULL,
                day_name TEXT NOT NULL,
                menu_type TEXT NOT NULL,
                expected_attendance INTEGER NOT NULL,
                weather TEXT NOT NULL,
                campus_event TEXT NOT NULL,
                q10_meals INTEGER NOT NULL,
                q25_meals INTEGER NOT NULL,
                q50_meals INTEGER NOT NULL,
                q75_meals INTEGER NOT NULL,
                q90_meals INTEGER NOT NULL,
                recommended_prep INTEGER NOT NULL,
                critical_fractile REAL NOT NULL,
                model_version TEXT NOT NULL,
                issued_by TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS closing_logs (
                closing_id INTEGER PRIMARY KEY AUTOINCREMENT,
                forecast_id TEXT NULL,
                service_date TEXT NOT NULL,
                menu_type TEXT NOT NULL,
                initial_prepared INTEGER NOT NULL,
                replenished_meals INTEGER NOT NULL DEFAULT 0,
                actual_consumed INTEGER NOT NULL,
                actual_waste INTEGER NOT NULL,
                forecast_error INTEGER NULL,
                recorded_by TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (service_date, menu_type)
            );
            CREATE TABLE IF NOT EXISTS model_registry (
                version_id TEXT PRIMARY KEY,
                algorithm TEXT NOT NULL,
                train_rows INTEGER NOT NULL,
                real_rows INTEGER NOT NULL,
                val_mae REAL NOT NULL,
                status TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM canteen_logs")
        count = cur.fetchone()[0]
        cur.close()
        conn.close()

    if count == 0:
        seed_simulated_dataset()


def check_db_health():
    try:
        init_database()
        mode = _detect_backend()
        conn = get_connection(use_db=True)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM canteen_logs")
        n = cur.fetchone()[0]
        cur.close()
        conn.close()
        label = "MySQL" if mode == "mysql" else "SQLite (Local)"
        return True, f"{label} Connected ({n} rows in smartplate_db)"
    except Exception as exc:
        return False, f"DB Error: {exc}"


def seed_simulated_dataset(days=365):
    rng = random.Random(42)
    menus = [
        ("Hyderabadi Veg Biryani", 1.18),
        ("Masala Dosa & Idli Combo", 1.04),
        ("Fried Rice & Manchurian", 0.96),
        ("North Indian Roti & Paneer", 0.92),
        ("South Indian Meals (Thali)", 1.00),
    ]
    weathers = [("Sunny", 1.02), ("Cloudy", 0.98), ("Rainy", 0.84)]
    events = [("Normal Day", 1.00), ("Exam Week", 0.88), ("College Fest", 1.28), ("Holiday", 0.42)]
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    start_date = datetime(2025, 11, 1)
    rows = []
    for i in range(days):
        dt = start_date + timedelta(days=i)
        dow = dt.weekday()
        is_wknd = 1 if dow >= 5 else 0

        if is_wknd:
            att = rng.randint(360, 560)
            ev, ev_mult = rng.choice([("Normal Day", 0.92), ("Holiday", 0.45), ("College Fest", 1.25)])
        else:
            att = rng.randint(840, 1180)
            ev, ev_mult = rng.choices(events, weights=[72, 16, 8, 4])[0]

        w_name, w_mult = rng.choices(weathers, weights=[62, 24, 14])[0]
        menu_name, m_mult = menus[(i + dow) % len(menus)]

        base_demand = att * 0.56 * ev_mult * w_mult * m_mult
        noise = rng.gauss(0, 24) + (rng.uniform(25, 65) if ev == "College Fest" else 0)
        actual = max(85, int(round(base_demand + noise)))

        trad_prep = int(round(actual * rng.uniform(1.13, 1.23)))
        waste_m = max(0, trad_prep - actual)
        rows.append((
            dt.strftime("%Y-%m-%d"),
            day_names[dow],
            dow,
            is_wknd,
            att,
            w_name,
            ev,
            menu_name,
            actual,
            trad_prep,
            0,
            waste_m,
            round(waste_m * 0.42, 2),
            "SIMULATED",
            "Simulation Seed",
        ))

    mode = _detect_backend()
    conn = get_connection(use_db=True)
    cur = conn.cursor()
    if mode == "mysql":
        cur.executemany("""
            INSERT IGNORE INTO canteen_logs
            (service_date, day_name, day_of_week, is_weekend, expected_attendance, weather,
             campus_event, menu_type, actual_meals, traditional_prep, replenished_meals,
             waste_meals, waste_kg, data_source, recorded_by)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, rows)
    else:
        cur.executemany("""
            INSERT OR IGNORE INTO canteen_logs
            (service_date, day_name, day_of_week, is_weekend, expected_attendance, weather,
             campus_event, menu_type, actual_meals, traditional_prep, replenished_meals,
             waste_meals, waste_kg, data_source, recorded_by)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, rows)
    conn.commit()
    cur.close()
    conn.close()


def load_logs_from_db():
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    if mode == "mysql":
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT id, DATE_FORMAT(service_date, '%Y-%m-%d') AS Date,
                   day_name AS Day, day_of_week AS DayOfWeek, is_weekend AS IsWeekend,
                   expected_attendance AS ExpectedAttendance, weather AS Weather,
                   campus_event AS CampusEvent, menu_type AS MenuType,
                   actual_meals AS ActualMeals, traditional_prep AS TraditionalPrep,
                   replenished_meals AS ReplenishedMeals, waste_meals AS WasteMeals,
                   CAST(waste_kg AS FLOAT) AS WasteKg, data_source AS DataSource,
                   recorded_by AS RecordedBy
            FROM canteen_logs
            ORDER BY service_date ASC, id ASC
        """)
        rows = cur.fetchall()
    else:
        cur = conn.cursor()
        cur.execute("""
            SELECT id, service_date AS Date,
                   day_name AS Day, day_of_week AS DayOfWeek, is_weekend AS IsWeekend,
                   expected_attendance AS ExpectedAttendance, weather AS Weather,
                   campus_event AS CampusEvent, menu_type AS MenuType,
                   actual_meals AS ActualMeals, traditional_prep AS TraditionalPrep,
                   replenished_meals AS ReplenishedMeals, waste_meals AS WasteMeals,
                   CAST(waste_kg AS REAL) AS WasteKg, data_source AS DataSource,
                   recorded_by AS RecordedBy
            FROM canteen_logs
            ORDER BY service_date ASC, id ASC
        """)
        rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows


def _upsert_canteen_log_on_cursor(cur, mode, r, data_source, recorded_by):
    """
    Executes a single canteen_logs upsert on an active cursor/transaction.
    Audit #4: Prevents CSV_IMPORT or SIMULATED records from silently overwriting ACTUAL_KITCHEN_LOG records.
    """
    dt = datetime.strptime(str(r["Date"]).strip(), "%Y-%m-%d")
    dow = dt.weekday()
    day_name = dt.strftime("%a")
    is_wknd = 1 if dow >= 5 else 0

    vals = (
        dt.strftime("%Y-%m-%d"),
        day_name,
        dow,
        is_wknd,
        int(r["ExpectedAttendance"]),
        str(r["Weather"]).strip(),
        str(r["CampusEvent"]).strip(),
        str(r["MenuType"]).strip(),
        int(r["ActualMeals"]),
        int(r["TraditionalPrep"]),
        int(r.get("ReplenishedMeals", 0)),
        int(r["WasteMeals"]),
        float(r["WasteKg"]),
        data_source,
        recorded_by,
    )

    if mode == "mysql":
        cur.execute("""
            INSERT INTO canteen_logs
            (service_date, day_name, day_of_week, is_weekend, expected_attendance, weather,
             campus_event, menu_type, actual_meals, traditional_prep, replenished_meals,
             waste_meals, waste_kg, data_source, recorded_by)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON DUPLICATE KEY UPDATE
                expected_attendance = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', expected_attendance, VALUES(expected_attendance)),
                weather = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', weather, VALUES(weather)),
                campus_event = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', campus_event, VALUES(campus_event)),
                actual_meals = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', actual_meals, VALUES(actual_meals)),
                traditional_prep = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', traditional_prep, VALUES(traditional_prep)),
                replenished_meals = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', replenished_meals, VALUES(replenished_meals)),
                waste_meals = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', waste_meals, VALUES(waste_meals)),
                waste_kg = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', waste_kg, VALUES(waste_kg)),
                recorded_by = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', recorded_by, VALUES(recorded_by)),
                data_source = IF(data_source = 'ACTUAL_KITCHEN_LOG' AND VALUES(data_source) != 'ACTUAL_KITCHEN_LOG', data_source, VALUES(data_source))
        """, vals)
        return cur.rowcount > 0
    else:
        cur.execute("""
            INSERT INTO canteen_logs
            (service_date, day_name, day_of_week, is_weekend, expected_attendance, weather,
             campus_event, menu_type, actual_meals, traditional_prep, replenished_meals,
             waste_meals, waste_kg, data_source, recorded_by)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(service_date, menu_type) DO UPDATE SET
                expected_attendance = excluded.expected_attendance,
                weather = excluded.weather,
                campus_event = excluded.campus_event,
                actual_meals = excluded.actual_meals,
                traditional_prep = excluded.traditional_prep,
                replenished_meals = excluded.replenished_meals,
                waste_meals = excluded.waste_meals,
                waste_kg = excluded.waste_kg,
                data_source = excluded.data_source,
                recorded_by = excluded.recorded_by
            WHERE canteen_logs.data_source != 'ACTUAL_KITCHEN_LOG'
               OR excluded.data_source = 'ACTUAL_KITCHEN_LOG'
        """, vals)
        return cur.rowcount > 0


def insert_validated_logs(records, data_source="CSV_IMPORT", recorded_by="System"):
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    cur = conn.cursor()
    inserted = 0
    skipped_protected = 0
    try:
        for r in records:
            changed = _upsert_canteen_log_on_cursor(cur, mode, r, data_source, recorded_by)
            if changed:
                inserted += 1
            else:
                skipped_protected += 1
        conn.commit()
    except Exception:
        conn.rollback()
        cur.close()
        conn.close()
        raise
    cur.close()
    conn.close()
    return {"inserted": inserted, "skipped_protected": skipped_protected}


def issue_forecast_record(
    service_date,
    day_name,
    menu_type,
    attendance,
    weather,
    event,
    q_preds,
    rec_prep,
    crit_fractile,
    model_version,
    issued_by,
):
    """
    Audit #5: Validates that service_date is a valid YYYY-MM-DD date and enforces that
    day_name matches the true calendar weekday of service_date.
    """
    init_database()
    mode = _detect_backend()
    dt = datetime.strptime(str(service_date).strip(), "%Y-%m-%d")
    canonical_date = dt.strftime("%Y-%m-%d")
    canonical_day = dt.strftime("%a")  # e.g., 'Mon', 'Tue'

    if day_name and str(day_name).strip()[:3].lower() != canonical_day.lower():
        raise ValueError(
            f"Forecast date/day mismatch: {canonical_date} is {canonical_day}, not {day_name}."
        )

    token = hashlib.md5(f"{canonical_date}-{menu_type}-{datetime.now().isoformat()}".encode()).hexdigest()[:4].upper()
    fid = f"FC-{canonical_date.replace('-', '')}-{token}"

    conn = get_connection(use_db=True)
    cur = conn.cursor()
    vals = (
        fid,
        canonical_date,
        canonical_day,
        menu_type,
        int(attendance),
        weather,
        event,
        int(q_preds["q10"]),
        int(q_preds["q25"]),
        int(q_preds["q50"]),
        int(q_preds["q75"]),
        int(q_preds["q90"]),
        int(rec_prep),
        round(float(crit_fractile), 3),
        model_version,
        issued_by,
    )
    try:
        if mode == "mysql":
            cur.execute("""
                INSERT INTO forecasts
                (forecast_id, service_date, day_name, menu_type, expected_attendance, weather, campus_event,
                 q10_meals, q25_meals, q50_meals, q75_meals, q90_meals, recommended_prep,
                 critical_fractile, model_version, issued_by)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, vals)
        else:
            cur.execute("""
                INSERT INTO forecasts
                (forecast_id, service_date, day_name, menu_type, expected_attendance, weather, campus_event,
                 q10_meals, q25_meals, q50_meals, q75_meals, q90_meals, recommended_prep,
                 critical_fractile, model_version, issued_by)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, vals)
        conn.commit()
    except Exception:
        conn.rollback()
        cur.close()
        conn.close()
        raise
    cur.close()
    conn.close()
    return fid


def load_recent_forecasts(limit=12):
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    if mode == "mysql":
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT forecast_id, DATE_FORMAT(service_date, '%Y-%m-%d') AS service_date,
                   day_name, menu_type, expected_attendance, weather, campus_event,
                   q10_meals, q50_meals, q90_meals, recommended_prep, model_version, issued_by,
                   DATE_FORMAT(created_at, '%Y-%m-%d %H:%i') AS created_at
            FROM forecasts
            ORDER BY created_at DESC
            LIMIT %s
        """, (int(limit),))
        rows = cur.fetchall()
    else:
        cur = conn.cursor()
        cur.execute("""
            SELECT forecast_id, service_date,
                   day_name, menu_type, expected_attendance, weather, campus_event,
                   q10_meals, q50_meals, q90_meals, recommended_prep, model_version, issued_by,
                   substr(created_at, 1, 16) AS created_at
            FROM forecasts
            ORDER BY created_at DESC
            LIMIT ?
        """, (int(limit),))
        rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows


def record_closing_with_linkage(
    service_date,
    menu_type,
    initial_prepared,
    replenished_meals,
    actual_consumed,
    forecast_id,
    attendance,
    weather,
    event,
    recorded_by,
    _simulate_second_write_failure=False,
):
    """
    Audit #4: Atomic single-transaction writer for both `closing_logs` and `canteen_logs`.
    - Validates `forecast_id` exists if provided.
    - Validates that the forecast's `service_date` and `menu_type` match the closing record.
    - Rolls back BOTH `closing_logs` and `canteen_logs` if any validation or DB error occurs.
    """
    init_database()
    mode = _detect_backend()
    dt = datetime.strptime(str(service_date).strip(), "%Y-%m-%d")
    canonical_date = dt.strftime("%Y-%m-%d")
    dow = dt.weekday()
    day_name = dt.strftime("%a")
    clean_menu = str(menu_type).strip()

    total_available = int(initial_prepared) + int(replenished_meals)
    if int(actual_consumed) < 0 or int(initial_prepared) < 0 or int(replenished_meals) < 0:
        raise ValueError("Meal counts cannot be negative.")
    if int(actual_consumed) > total_available:
        raise ValueError(
            f"Actual consumed ({actual_consumed}) cannot exceed initial prep + replenishment ({total_available})."
        )

    actual_waste = max(0, total_available - int(actual_consumed))
    conn = get_connection(use_db=True)
    ph = "%s" if mode == "mysql" else "?"
    cur = conn.cursor(dictionary=True) if mode == "mysql" else conn.cursor()

    try:
        if mode == "mysql":
            conn.start_transaction()
        else:
            cur.execute("BEGIN")

        # 1. Prevent duplicate closing slot
        cur.execute(
            f"SELECT closing_id FROM closing_logs WHERE service_date = {ph} AND menu_type = {ph}",
            (canonical_date, clean_menu),
        )
        if cur.fetchone():
            raise ValueError(f"Duplicate closing record blocked: {canonical_date} ({clean_menu}) is already logged.")

        # 2. Validate forecast_id existence and exact date + menu match
        forecast_error = None
        clean_fid = forecast_id.strip() if forecast_id and forecast_id.strip() not in ("", "None", "None (Ad-hoc Closing)") else None
        if clean_fid:
            cur.execute(
                f"SELECT forecast_id, service_date, menu_type, q50_meals FROM forecasts WHERE forecast_id = {ph}",
                (clean_fid,),
            )
            frow = cur.fetchone()
            if not frow:
                raise ValueError(f"Invalid forecast_id '{clean_fid}': forecast record does not exist.")
            fdict = dict(frow)
            fc_date = str(fdict["service_date"])[:10]
            fc_menu = str(fdict["menu_type"]).strip()
            if fc_date != canonical_date:
                raise ValueError(
                    f"Forecast date mismatch: Forecast '{clean_fid}' was issued for {fc_date}, not {canonical_date}."
                )
            if fc_menu != clean_menu:
                raise ValueError(
                    f"Forecast menu mismatch: Forecast '{clean_fid}' was issued for '{fc_menu}', not '{clean_menu}'."
                )
            forecast_error = abs(int(actual_consumed) - int(fdict["q50_meals"]))

        # 3. Write #1 -> closing_logs
        cur.execute(f"""
            INSERT INTO closing_logs
            (forecast_id, service_date, menu_type, initial_prepared, replenished_meals,
             actual_consumed, actual_waste, forecast_error, recorded_by)
            VALUES ({ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph})
        """, (
            clean_fid,
            canonical_date,
            clean_menu,
            int(initial_prepared),
            int(replenished_meals),
            int(actual_consumed),
            int(actual_waste),
            forecast_error,
            recorded_by,
        ))

        if _simulate_second_write_failure:
            raise RuntimeError("Simulated database failure on second write to verify atomic rollback.")

        # 4. Write #2 -> canteen_logs on the SAME cursor/transaction
        _upsert_canteen_log_on_cursor(
            cur,
            mode,
            {
                "Date": canonical_date,
                "Day": day_name,
                "DayOfWeek": dow,
                "IsWeekend": 1 if dow >= 5 else 0,
                "ExpectedAttendance": int(attendance),
                "Weather": weather,
                "CampusEvent": event,
                "MenuType": clean_menu,
                "ActualMeals": int(actual_consumed),
                "TraditionalPrep": int(initial_prepared),
                "ReplenishedMeals": int(replenished_meals),
                "WasteMeals": int(actual_waste),
                "WasteKg": round(actual_waste * 0.42, 2),
            },
            data_source="ACTUAL_KITCHEN_LOG",
            recorded_by=recorded_by,
        )

        conn.commit()
    except Exception:
        conn.rollback()
        cur.close()
        conn.close()
        raise

    cur.close()
    conn.close()
    return {"actual_waste": actual_waste, "forecast_error": forecast_error, "forecast_id": clean_fid}


def load_closing_logs(limit=15):
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    if mode == "mysql":
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT c.closing_id, c.forecast_id, DATE_FORMAT(c.service_date, '%Y-%m-%d') AS service_date,
                   c.menu_type, c.initial_prepared, c.replenished_meals, c.actual_consumed,
                   c.actual_waste, c.forecast_error, c.recorded_by, f.q50_meals AS predicted_q50
            FROM closing_logs c
            LEFT JOIN forecasts f ON c.forecast_id = f.forecast_id
            ORDER BY c.closing_id DESC
            LIMIT %s
        """, (int(limit),))
        rows = cur.fetchall()
    else:
        cur = conn.cursor()
        cur.execute("""
            SELECT c.closing_id, c.forecast_id, c.service_date,
                   c.menu_type, c.initial_prepared, c.replenished_meals, c.actual_consumed,
                   c.actual_waste, c.forecast_error, c.recorded_by, f.q50_meals AS predicted_q50
            FROM closing_logs c
            LEFT JOIN forecasts f ON c.forecast_id = f.forecast_id
            ORDER BY c.closing_id DESC
            LIMIT ?
        """, (int(limit),))
        rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows


def save_model_registry_entry(version_id, algorithm, train_rows, real_rows, val_mae, status, notes):
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    cur = conn.cursor()
    vals = (version_id, algorithm, int(train_rows), int(real_rows), round(float(val_mae), 2), status, notes)
    if mode == "mysql":
        cur.execute("""
            INSERT INTO model_registry (version_id, algorithm, train_rows, real_rows, val_mae, status, notes)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON DUPLICATE KEY UPDATE
                val_mae = VALUES(val_mae),
                status = VALUES(status),
                notes = VALUES(notes)
        """, vals)
    else:
        cur.execute("""
            INSERT INTO model_registry (version_id, algorithm, train_rows, real_rows, val_mae, status, notes)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(version_id) DO UPDATE SET
                val_mae = excluded.val_mae,
                status = excluded.status,
                notes = excluded.notes
        """, vals)
    conn.commit()
    cur.close()
    conn.close()


def load_model_registry(limit=8):
    init_database()
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    if mode == "mysql":
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT version_id, algorithm, train_rows, real_rows,
                   CAST(val_mae AS FLOAT) AS val_mae, status, notes,
                   DATE_FORMAT(created_at, '%Y-%m-%d %H:%i') AS created_at
            FROM model_registry
            ORDER BY created_at DESC
            LIMIT %s
        """, (int(limit),))
        rows = cur.fetchall()
    else:
        cur = conn.cursor()
        cur.execute("""
            SELECT version_id, algorithm, train_rows, real_rows,
                   CAST(val_mae AS REAL) AS val_mae, status, notes,
                   substr(created_at, 1, 16) AS created_at
            FROM model_registry
            ORDER BY created_at DESC
            LIMIT ?
        """, (int(limit),))
        rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows


def reset_db_to_default():
    mode = _detect_backend()
    conn = get_connection(use_db=True)
    cur = conn.cursor()
    if mode == "mysql":
        cur.execute("TRUNCATE TABLE closing_logs")
        cur.execute("TRUNCATE TABLE forecasts")
        cur.execute("TRUNCATE TABLE model_registry")
        cur.execute("TRUNCATE TABLE canteen_logs")
    else:
        cur.executescript("""
            DELETE FROM closing_logs;
            DELETE FROM forecasts;
            DELETE FROM model_registry;
            DELETE FROM canteen_logs;
        """)
    conn.commit()
    cur.close()
    conn.close()
    seed_simulated_dataset()
