# PPP.CNC

แปลงไฟล์ EPS จาก CorelDRAW เป็นไฟล์ตัด G-code (.tap) แบบเดียวกับ Vectric Cut2D ของพิพัฒนพงศ์การช่าง
ใช้งาน: https://verrcetti.github.io/ppp-cnc/

- `engine/` เครื่องคำนวณ (Python): `eps.py` อ่าน EPS · `cam.py` ทางเดินดอก + เขียน .tap · `check.py` ตรวจไฟล์ .tap แยกอิสระ · `app.py` ตัวเชื่อมกับแอป
- `pyodide/` Python ในเบราว์เซอร์ 0.27.7 + numpy + shapely (ใช้ออฟไลน์ได้)
- `tests/` เทียบกับไฟล์ Cut2D จริงและทดสอบตัวตรวจด้วยไฟล์ที่ทำผิดโดยตั้งใจ

## ออกรุ่นใหม่
แก้ `APP_VER` + ป้าย `.ver` ใน index.html, `VER` ใน sw.js และ version.json ให้ตรงกันทุกครั้ง
ห้ามเปลี่ยน `id` ใน manifest (`/ppp-cnc/`) ไม่งั้นแอปที่ติดตั้งไว้จะกลายเป็นแอปใหม่

พัฒนาโดย พิสิษฐ์ ชัยศรีโสภณกิจ (Bird)
