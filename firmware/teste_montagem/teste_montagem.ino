// Teste da montagem: MPU6050 (I2C, SDA 21, SCL 22) e buzzer (D23).
// Procura dispositivos I2C, le o WHO_AM_I do MPU6050, configura +-16 g,
// mostra a aceleracao em g e apita o buzzer.
#include <Wire.h>

const int PINO_BUZZER = 23;
const uint8_t MPU = 0x68;

void escreve(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU); Wire.write(reg); Wire.write(val); Wire.endTransmission();
}
uint8_t le1(uint8_t reg) {
  Wire.beginTransmission(MPU); Wire.write(reg); Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

void apita() {
  tone(PINO_BUZZER, 2000, 300);   // buzzer passivo
  delay(400);
  digitalWrite(PINO_BUZZER, HIGH); // buzzer ativo
  delay(300);
  digitalWrite(PINO_BUZZER, LOW);
}

void setup() {
  Serial.begin(115200);
  delay(500);
  pinMode(PINO_BUZZER, OUTPUT);
  Wire.begin(21, 22);
  Serial.println("\n=== Teste da montagem ===");

  int achou = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf("I2C: dispositivo em 0x%02X\n", a); achou++; }
  }
  if (!achou) Serial.println("I2C: NENHUM dispositivo (confira SDA/SCL/VCC/GND)");

  uint8_t who = le1(0x75);
  Serial.printf("WHO_AM_I = 0x%02X\n", who);
  escreve(0x6B, 0x00);  // acorda o MPU6050
  escreve(0x1C, 0x18);  // +-16 g (2048 LSB/g)
  delay(50);

  Serial.println("Buzzer: apitando...");
  apita();
}

void loop() {
  Wire.beginTransmission(MPU); Wire.write(0x3B); Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)6);
  if (Wire.available() == 6) {
    int16_t ax = (Wire.read() << 8) | Wire.read();
    int16_t ay = (Wire.read() << 8) | Wire.read();
    int16_t az = (Wire.read() << 8) | Wire.read();
    float gx = ax / 2048.0, gy = ay / 2048.0, gz = az / 2048.0;
    Serial.printf("ax=%6.2f  ay=%6.2f  az=%6.2f  |a|=%5.2f g\n", gx, gy, gz, sqrt(gx*gx + gy*gy + gz*gz));
  } else {
    Serial.println("falha na leitura do MPU6050");
  }
  delay(250);
}
