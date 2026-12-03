/*
  FindMyStuff indicator — lights an LED for the zone where an object was last seen.

  The FindMyStuff serial bridge sends one line per memory event:
      EVT,<type>,<object>,<zone>,<x_cm>,<y_cm>
  e.g.
      EVT,moved,Keys,Entrance shelf,462,355

  This sketch keeps one LED per zone. When the object named in WATCH_OBJECT
  moves, the LED of its new zone lights up; when it goes missing, all LEDs
  blink so you know to look in storage (drawers, bags).

  Wiring: LED + 220 Ω resistor from each pin in ZONE_PINS to GND.
  Enable the bridge in config:  integrations: {serial: {enabled: true, port: /dev/ttyACM0}}

  Status: example sketch; compiles for AVR boards (Uno/Nano). Adapt ZONES to
  your own config/room zones.
*/

const char* WATCH_OBJECT = "Keys";
const char* ZONES[]   = {"Study table", "Bookshelf", "Charging station", "Sofa", "Coffee table", "Entrance shelf"};
const int   ZONE_PINS[] = {2, 3, 4, 5, 6, 7};
const int   N_ZONES = sizeof(ZONE_PINS) / sizeof(ZONE_PINS[0]);

char line[96];
int  len = 0;
bool missing = false;

void allLeds(int level) {
  for (int i = 0; i < N_ZONES; i++) digitalWrite(ZONE_PINS[i], level);
}

// Returns the n-th comma-separated field of `s` (0-based) into `out`.
bool field(const char* s, int n, char* out, int outLen) {
  int f = 0, j = 0;
  for (int i = 0; s[i] && f <= n; i++) {
    if (s[i] == ',') { f++; continue; }
    if (f == n && j < outLen - 1) out[j++] = s[i];
  }
  out[j] = '\0';
  return f >= n;
}

void handle(const char* msg) {
  char tag[8], type[16], object[32], zone[32];
  if (!field(msg, 0, tag, sizeof tag) || strcmp(tag, "EVT") != 0) return;
  field(msg, 1, type, sizeof type);
  field(msg, 2, object, sizeof object);
  field(msg, 3, zone, sizeof zone);
  if (strcmp(object, WATCH_OBJECT) != 0) return;

  missing = strcmp(type, "missing") == 0;
  allLeds(LOW);
  if (!missing) {
    for (int i = 0; i < N_ZONES; i++) {
      if (strcmp(zone, ZONES[i]) == 0) digitalWrite(ZONE_PINS[i], HIGH);
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < N_ZONES; i++) pinMode(ZONE_PINS[i], OUTPUT);
  allLeds(LOW);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line[len] = '\0';
      handle(line);
      len = 0;
    } else if (c != '\r' && len < (int)sizeof(line) - 1) {
      line[len++] = c;
    }
  }
  if (missing) {
    allLeds((millis() / 400) % 2 ? HIGH : LOW);
  }
}
