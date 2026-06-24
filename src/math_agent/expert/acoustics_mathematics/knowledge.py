"""Knowledge base for the Acoustics Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "acoustics_mathematics": (
        "Acoustics mathematics studies sound waves, frequency, wavelength, "
        "period, pressure, intensity, decibels, resonance, Doppler shifts, "
        "impedance, reflection, absorption, and sound propagation."
    ),
    "wave_speed": (
        "The basic sound-wave relation is v = fλ, where v is wave speed, "
        "f is frequency, and λ is wavelength."
    ),
    "frequency": (
        "Frequency is the number of cycles per second, measured in hertz. "
        "For a wave, f = v/λ."
    ),
    "wavelength": (
        "Wavelength is the spatial distance of one wave cycle. "
        "For a wave, λ = v/f."
    ),
    "period": (
        "Period is the time for one cycle. It is the inverse of frequency: T = 1/f."
    ),
    "angular_frequency": (
        "Angular frequency measures oscillation rate in radians per second: ω = 2πf."
    ),
    "decibel_level": (
        "Sound intensity level is β = 10 log10(I/I0), where I0 is usually "
        "1e-12 W/m² for airborne sound."
    ),
    "intensity_ratio": (
        "The intensity ratio from decibels is I/I0 = 10^(β/10)."
    ),
    "sound_pressure_level": (
        "Sound pressure level is Lp = 20 log10(p/p0), where p0 is usually "
        "20 µPa in air."
    ),
    "pressure_ratio": (
        "Pressure ratio from decibels is p/p0 = 10^(Lp/20)."
    ),
    "beats": (
        "Beat frequency occurs when two close frequencies interfere: "
        "f_beat = |f2 - f1|."
    ),
    "harmonics": (
        "Harmonics are integer multiples of a fundamental frequency: fn = n f1."
    ),
    "open_pipe": (
        "An open-open pipe supports harmonics fn = n v/(2L), where n = 1,2,3,..."
    ),
    "closed_pipe": (
        "A closed-open pipe supports odd harmonics only: fn = n v/(4L), "
        "where n = 1,3,5,..."
    ),
    "doppler_effect": (
        "The Doppler effect changes observed frequency due to relative motion "
        "between source and observer."
    ),
    "inverse_square_intensity": (
        "For a point source in free space, intensity decreases with distance "
        "as I2 = I1(r1/r2)^2."
    ),
    "acoustic_impedance": (
        "Characteristic acoustic impedance is Z = ρc, where ρ is medium density "
        "and c is sound speed."
    ),
    "reflection_coefficient": (
        "At normal incidence, pressure reflection coefficient is "
        "Rp = (Z2 - Z1)/(Z2 + Z1), and intensity reflection coefficient is Rp²."
    ),
    "transmission_coefficient": (
        "At normal incidence, pressure transmission coefficient is Tp = 2Z2/(Z1 + Z2), "
        "and intensity transmission coefficient is 4Z1Z2/(Z1 + Z2)^2."
    ),
    "reverberation_time": (
        "Sabine reverberation time is approximated by T60 = 0.161 V / A, where V is room volume and A is total absorption area."
    ),
}


RELATED: dict[str, list[str]] = {
    "speed_from_frequency_wavelength": ["wave_speed", "frequency", "wavelength"],
    "frequency_from_speed_wavelength": ["wave_speed", "frequency", "wavelength"],
    "wavelength_from_speed_frequency": ["wave_speed", "frequency", "wavelength"],
    "period_from_frequency": ["period", "frequency"],
    "angular_frequency": ["angular_frequency", "frequency"],
    "decibel_level": ["decibel_level", "intensity_ratio"],
    "intensity_ratio": ["intensity_ratio", "decibel_level"],
    "sound_pressure_level": ["sound_pressure_level", "pressure_ratio"],
    "pressure_ratio": ["pressure_ratio", "sound_pressure_level"],
    "beat_frequency": ["beats", "frequency"],
    "harmonic_frequency": ["harmonics", "frequency"],
    "open_pipe": ["open_pipe", "harmonics", "wave_speed"],
    "closed_pipe": ["closed_pipe", "harmonics", "wave_speed"],
    "doppler_effect": ["doppler_effect", "frequency", "wave_speed"],
    "inverse_square_intensity": ["inverse_square_intensity", "decibel_level"],
    "acoustic_impedance": ["acoustic_impedance", "wave_speed"],
    "reflection_coefficient": ["reflection_coefficient", "acoustic_impedance"],
    "transmission_coefficient": ["transmission_coefficient", "acoustic_impedance"],
    "reverberation_time": ["reverberation_time", "acoustics_mathematics"],
}


def notes_for(topic: str) -> list[str]:
    """Return knowledge notes related to a parsed acoustics topic."""

    keys = RELATED.get(topic, [topic, "acoustics_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]