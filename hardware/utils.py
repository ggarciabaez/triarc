from serial.tools.list_ports import comports

def find_port_by_vid_pid(vid, pid):
    ports = list(comports())

    for port in ports:
        if port.vid == vid and port.pid == pid:
            return port.device
    return None