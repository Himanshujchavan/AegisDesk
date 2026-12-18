# Password and VPN Policy
**Effective Date:** 2026-01-01
**Policy Code:** IT-VPN-04
**Owner:** IT Infrastructure (`it-helpdesk@company.example`)

## §1 Corporate Password Standards and Reset
Corporate SSO passwords must be at least **14 characters long**, unique to AegisDesk, and must never be reused across personal accounts or shared with colleagues. Passwords do not expire on a fixed calendar cycle unless a compromise is suspected or triggered under policy **`IT-VPN-04`**. To **reset your corporate password**, visit the SSO Self-Service Portal (`sso.company.example/reset`), verify with MFA, and choose a new password (or raise an IT Helpdesk ticket if locked out).

## §2 Multi-Factor Authentication (MFA)
MFA is mandatory for all corporate SSO, email, cloud console, and VPN logins. Employees must enroll using an approved **FIDO2 hardware security key** or **TOTP authenticator app**; SMS-only verification is disabled for production and VPN access.

## §3 VPN Setup and Reset Procedure
To connect to internal engineering or HR networks remotely, employees must use the **WireGuard Enterprise VPN client** authenticated via corporate SSO + MFA.

If your VPN credentials or tunnel profile stop working, follow the **`IT-VPN-04` VPN Password & Profile Reset** steps:
1. Navigate to the internal **SSO Self-Service Portal** (`sso.company.example/reset`) and authenticate with your registered MFA device.
2. Select **Reset VPN Token & Rotate Password**, then confirm the action to generate a fresh WireGuard profile certificate.
3. Re-import the new `.conf` profile into the WireGuard client and reconnect.
4. If you are locked out of both SSO and MFA, raise an **IT Helpdesk ticket** (or email `it-helpdesk@company.example` from your verified backup contact) citing code **`IT-VPN-04`** for live identity verification and manual token reset.
