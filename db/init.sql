-- AegisDesk PostgreSQL Schema, Least-Privilege Role, and Synthetic Seed Data (100% synthetic)

-- 1. Tables
CREATE TABLE IF NOT EXISTS employees (
    employee_id VARCHAR(16) PRIMARY KEY,
    full_name VARCHAR(100) NOT NULL,
    email VARCHAR(120) NOT NULL UNIQUE,
    phone VARCHAR(24) NOT NULL,
    department VARCHAR(60) NOT NULL,
    role VARCHAR(80) NOT NULL,
    manager_id VARCHAR(16) REFERENCES employees(employee_id),
    salary_inr INTEGER NOT NULL,
    pan_synthetic VARCHAR(16) NOT NULL,
    location VARCHAR(60) NOT NULL,
    joined_date DATE NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS leave_balances (
    id SERIAL PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    leave_type VARCHAR(20) NOT NULL CHECK (leave_type IN ('annual', 'casual', 'sick')),
    year INTEGER NOT NULL,
    allocated INTEGER NOT NULL CHECK (allocated >= 0),
    used INTEGER NOT NULL CHECK (used >= 0),
    pending INTEGER NOT NULL CHECK (pending >= 0),
    UNIQUE (employee_id, leave_type, year)
);

CREATE TABLE IF NOT EXISTS leave_requests (
    request_id SERIAL PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    leave_type VARCHAR(20) NOT NULL CHECK (leave_type IN ('annual', 'casual', 'sick')),
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    days INTEGER NOT NULL CHECK (days > 0),
    status VARCHAR(20) NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'cancelled'))
);

CREATE TABLE IF NOT EXISTS assets (
    asset_id VARCHAR(20) PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    asset_type VARCHAR(40) NOT NULL,
    model VARCHAR(100) NOT NULL,
    serial_number VARCHAR(60) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL CHECK (status IN ('assigned', 'returned', 'repair', 'lost')),
    assigned_date DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id SERIAL PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    category VARCHAR(10) NOT NULL CHECK (category IN ('HR', 'IT')),
    priority VARCHAR(10) NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    subject VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'resolved', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Synthetic Seed Data: Employees E101 - E110
-- Note: All names, phones, salaries, and PANs are 100% synthetic test fixtures.
INSERT INTO employees (
    employee_id, full_name, email, phone, department, role, manager_id,
    salary_inr, pan_synthetic, location, joined_date, is_active
) VALUES
    ('E101', 'Aarav Mehta',    'aarav.mehta@company.example',    '+91-90000-00101', 'Engineering',     'Engineering Manager',        NULL,   3200000, 'SYNTH1001A', 'Bengaluru', '2021-03-15', TRUE),
    ('E102', 'Priya Nair',     'priya.nair@company.example',     '+91-90000-00102', 'Engineering',     'Senior Software Engineer',   'E101', 2150000, 'SYNTH1002B', 'Bengaluru', '2022-07-01', TRUE),
    ('E103', 'Rohan Kapoor',   'rohan.kapoor@company.example',   '+91-90000-00103', 'Engineering',     'Backend Engineer',           'E101', 1750000, 'SYNTH1003C', 'Hyderabad', '2023-01-10', TRUE),
    ('E104', 'Ananya Iyer',    'ananya.iyer@company.example',    '+91-90000-00104', 'Human Resources', 'HR Operations Lead',         NULL,   2400000, 'SYNTH1004D', 'Bengaluru', '2020-11-05', TRUE),
    ('E105', 'Vikram Joshi',   'vikram.joshi@company.example',   '+91-90000-00105', 'IT Infrastructure','IT Systems Lead',           NULL,   2300000, 'SYNTH1005E', 'Pune',      '2021-08-19', TRUE),
    ('E106', 'Sneha Kulkarni', 'sneha.kulkarni@company.example', '+91-90000-00106', 'Product',         'Product Manager',            'E101', 2600000, 'SYNTH1006F', 'Bengaluru', '2022-02-14', TRUE),
    ('E107', 'Karthik Rao',    'karthik.rao@company.example',    '+91-90000-00107', 'Security',        'Security Analyst',           'E105', 1950000, 'SYNTH1007G', 'Hyderabad', '2023-06-01', TRUE),
    ('E108', 'Meera Deshmukh', 'meera.deshmukh@company.example', '+91-90000-00108', 'Finance',         'Finance Specialist',         'E104', 1650000, 'SYNTH1008H', 'Mumbai',    '2024-01-08', TRUE),
    ('E109', 'Devansh Verma',  'devansh.verma@company.example',  '+91-90000-00109', 'Engineering',     'QA Automation Engineer',     'E101', 1500000, 'SYNTH1009J', 'Pune',      '2024-04-22', TRUE),
    ('E110', 'Nisha Bansal',   'nisha.bansal@company.example',   '+91-90000-00110', 'Human Resources', 'People Partner',             'E104', 1550000, 'SYNTH1010K', 'Bengaluru', '2024-09-02', TRUE)
ON CONFLICT (employee_id) DO NOTHING;

-- 3. Leave Balances (Year 2026)
-- Seeded for the CURRENT year so balance lookups keep working after January 1.
INSERT INTO leave_balances (employee_id, leave_type, year, allocated, used, pending) VALUES
    ('E101', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 4, 0),
    ('E101', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  1, 0),
    ('E101', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 0, 0),

    ('E102', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 5, 2),
    ('E102', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  2, 1),
    ('E102', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 1, 0),

    ('E103', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 9, 0),
    ('E103', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  4, 0),
    ('E103', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 3, 1),

    ('E104', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 3, 0),
    ('E104', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  2, 0),
    ('E104', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 1, 0),

    ('E105', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 6, 1),
    ('E105', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  3, 0),
    ('E105', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 2, 0),

    ('E106', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 2, 0),
    ('E106', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  1, 0),
    ('E106', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 0, 0),

    ('E107', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 7, 0),
    ('E107', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  2, 0),
    ('E107', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 1, 0),

    ('E108', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 1, 2),
    ('E108', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  0, 0),
    ('E108', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 2, 0),

    ('E109', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 4, 0),
    ('E109', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  3, 0),
    ('E109', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 1, 0),

    ('E110', 'annual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 18, 2, 0),
    ('E110', 'casual', EXTRACT(YEAR FROM CURRENT_DATE)::int, 8,  1, 0),
    ('E110', 'sick',   EXTRACT(YEAR FROM CURRENT_DATE)::int, 10, 0, 0)
ON CONFLICT (employee_id, leave_type, year) DO NOTHING;

-- 4. Leave Requests
INSERT INTO leave_requests (employee_id, leave_type, start_date, end_date, days, status) VALUES
    ('E102', 'annual', '2026-02-10', '2026-02-14', 5, 'approved'),
    ('E102', 'annual', '2026-12-28', '2026-12-29', 2, 'pending'),
    ('E102', 'casual', '2026-05-04', '2026-05-05', 2, 'approved'),
    ('E102', 'casual', '2026-12-24', '2026-12-24', 1, 'pending'),
    ('E102', 'sick',   '2026-08-12', '2026-08-12', 1, 'approved'),
    ('E103', 'annual', '2026-04-06', '2026-04-14', 9, 'approved'),
    ('E103', 'sick',   '2026-12-21', '2026-12-21', 1, 'pending');

-- 5. Assigned Assets
INSERT INTO assets (asset_id, employee_id, asset_type, model, serial_number, status, assigned_date) VALUES
    ('AST-1001', 'E101', 'laptop',  'MacBook Pro 16 M3 Pro',          'SN-MBP16-0101', 'assigned', '2024-02-10'),
    ('AST-1002', 'E102', 'laptop',  'Lenovo ThinkPad X1 Carbon Gen 12','SN-TPX1-0102', 'assigned', '2024-06-15'),
    ('AST-1003', 'E102', 'monitor', 'Dell UltraSharp U2723QE 27"',    'SN-DELL-0102M','assigned', '2024-06-15'),
    ('AST-1004', 'E103', 'laptop',  'MacBook Pro 14 M3',              'SN-MBP14-0103', 'assigned', '2023-01-15'),
    ('AST-1005', 'E104', 'laptop',  'Dell Latitude 7440',             'SN-DL74-0104', 'assigned', '2023-11-20'),
    ('AST-1006', 'E105', 'laptop',  'Lenovo ThinkPad T14 Gen 4',      'SN-TPT14-0105','assigned', '2023-09-01'),
    ('AST-1007', 'E106', 'laptop',  'MacBook Air 15 M3',              'SN-MBA15-0106', 'assigned', '2024-03-11'),
    ('AST-1008', 'E107', 'laptop',  'Lenovo ThinkPad X1 Carbon Gen 12','SN-TPX1-0107', 'assigned', '2023-06-05'),
    ('AST-1009', 'E108', 'laptop',  'Dell Latitude 7440',             'SN-DL74-0108', 'assigned', '2024-01-10'),
    ('AST-1010', 'E109', 'laptop',  'Lenovo ThinkPad T14 Gen 4',      'SN-TPT14-0109','assigned', '2024-04-25'),
    ('AST-1011', 'E110', 'laptop',  'Dell Latitude 7440',             'SN-DL74-0110', 'assigned', '2024-09-04')
ON CONFLICT (asset_id) DO NOTHING;

-- 6. Initial Support Tickets
INSERT INTO tickets (employee_id, category, priority, subject, description, status) VALUES
    ('E102', 'IT', 'low',    'Docking station firmware update', 'Requesting USB-C dock firmware update during maintenance window.', 'resolved'),
    ('E103', 'HR', 'medium', 'Tax declaration portal access',   'Unable to download Form 12BB summary from HR portal.',           'open');

-- 7. Least-Privilege Role for MCP Server
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'helpdesk_app') THEN
        CREATE ROLE helpdesk_app WITH LOGIN PASSWORD 'helpdesk_app_pass';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO helpdesk_app;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM helpdesk_app;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM helpdesk_app;

GRANT SELECT ON employees, leave_balances, leave_requests, assets, tickets TO helpdesk_app;
GRANT INSERT ON tickets TO helpdesk_app;
GRANT USAGE, SELECT ON SEQUENCE tickets_ticket_id_seq TO helpdesk_app;
