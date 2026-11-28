import glob
from os import path as files
from threading import Thread
from time import sleep, time

from evdev import InputDevice, ecodes


class XboxController(object):
    MAX_TRIG_VAL = 1024
    MAX_JOY_VAL = 32768
    MAP = {
        "Microsoft X-Box One Elite 2 pad": {
            0: "LJoyX",
            1: "LJoyY",
            3: "RJoyX",
            4: "RJoyY",
            2: "LT",
            5: "RT",
            304: "A",
            305: "B",
            307: "X",
            308: "Y",
            310: "LB",
            311: "RB",
            317: "LJoyB",
            318: "RJoyB",
            16: "DX",
            17: "DY",
            314: "Back",
            315: "Start",
        },
        "default": {
            0: "LJoyX",
            1: "LJoyY",
            2: "RJoyX",
            5: "RJoyY",
            10: "LT",
            9: "RT",
            304: "A",
            305: "B",
            307: "X",
            308: "Y",
            310: "LB",
            311: "RB",
            317: "LJoyB",
            318: "RJoyB",
            16: "DX",
            17: "DY",
            158: "Back",
            315: "Start",
        },
    }

    def __init__(self, deadzone=0.1, retries=5, stall=5):
        self.retries = retries
        self.stall = stall

        self.device_file = ""
        self.gamepad = None
        self.conn_t = None
        self.mapping = None
        self.connect()
        self.deadzone = deadzone

        all_attrs = list(self.MAP["default"].values()) + ["UD", "DD", "LD", "RD"]
        for attr in all_attrs:
            if attr not in ("DX", "DY"):
                setattr(self, attr, 0)

        self._monitor_thread = Thread(target=self._monitor_controller, daemon=True)
        self._monitor_thread.start()

    def DX(self, value):
        self.LD = max(0, -value)
        self.RD = max(0, value)

    def DY(self, value):
        self.UD = max(0, -value)
        self.DD = max(0, value)

    def connect(self):
        existing = []
        names = [
            "Generic X-Box pad",
            "Xbox Wireless Controller",
            "Microsoft X-Box One S pad",
            "Microsoft X-Box One Elite 2 pad",
        ]
        for i in range(50):
            if files.exists(f"/dev/input/event{i}"):
                existing.append(f"/dev/input/event{i}")
            if files.exists(f"/dev/input/js{i}"):
                existing.append(f"/dev/input/js{i}")
        for device in existing:
            try:
                gamepad = InputDevice(device)
                if gamepad.name in names:
                    self.device_file = device
                    self.conn_t = time()
                    self.gamepad = gamepad
                    self.mapping = XboxController.MAP.get(
                        gamepad.name, XboxController.MAP["default"]
                    )
                    break
            except OSError:
                continue
        else:
            raise OSError("No controller found")

    def read(self):  # return the buttons/triggers that you care about in this methode
        reads = [
            self.LJoyX,
            self.LJoyY,
            self.RJoyX,
            self.RJoyY,
            self.RT,
            self.A,
            self.Back,
            self.Start,
        ]

        return [self._clean(i) for i in reads]

    def _clean(self, x):  # Filter out the inputs.
        return round(x, 2) if not self.deadzone > x > -self.deadzone else 0

    def _monitor_controller(self):
        try:
            start = self.conn_t
            for event in self.gamepad.read_loop():
                if event.type == 0:
                    continue
                if self.conn_t != start:
                    break
                if not files.exists(self.device_file):
                    print("Controller has disconnected. Trying to reconnect...")
                    # Indicates that the controller disconnected.
                    for i in range(self.retries):
                        try:
                            self.connect()
                            # Need to work on this, the reassignment of self.gamepad may break this loop.
                            self._monitor_thread = Thread(
                                target=self._monitor_controller, daemon=True
                            )
                            self._monitor_thread.start()
                            break
                        except OSError:
                            sleep(self.stall)
                    else:  # If the max amount of retries is reached
                        raise OSError(
                            "[ERROR] Controller: Could not reconnect to controller."
                        )
                    continue

                # Mapping logic
                call = self.mapping.get(event.code)
                if call:
                    attr = getattr(self, call, None)
                    if callable(attr):
                        attr(event.value)
                    else:
                        # Special handling for Joysticks and Triggers
                        if "JoyX" in call:
                            val = self._clean(event.value / XboxController.MAX_JOY_VAL)
                        elif "JoyY" in call:
                            val = self._clean(
                                -(event.value / XboxController.MAX_JOY_VAL)
                            )
                        elif call in ["LT", "RT"]:
                            val = self._clean(event.value / XboxController.MAX_TRIG_VAL)
                        else:
                            val = event.value
                        setattr(self, call, val)

        except Exception as e:
            print(e)
            print("Controller has disconnected. Trying to reconnect...")
            # Indicates that the controller disconnected.
            for i in range(self.retries):
                try:
                    self.connect()
                    # Need to work on this, the reassignment of self.gamepad may break this loop.
                    self._monitor_thread = Thread(
                        target=self._monitor_controller, daemon=True
                    )
                    self._monitor_thread.start()
                    break
                except OSError:
                    sleep(self.stall)
            else:  # If the max amount of retries is reached
                raise OSError("[ERROR] Controller: Could not reconnect to controller.")

    @staticmethod
    def edge(pulse, last, rising=True):
        status = (pulse if rising else not pulse) and pulse != last
        return status, pulse

    def setTrigger(self, button_name, f, rising=True, polling=1 / 120, **kwargs):
        last = False

        def trigger(**kwargs):
            nonlocal last
            while True:
                button = getattr(self, button_name)
                pulse, last = self.edge(button, last, rising)
                if pulse:
                    f(**kwargs)
                sleep(polling)

        Thread(target=trigger, kwargs=kwargs, daemon=True).start()
        print(f"Trigger set for {button_name} button.")
